import unittest

from piedomains import score_government, score_government_html

TOWN = """City council agendas and minutes. City of Example official website.
Find your district, contact the mayor or city clerk, view public meeting notices,
and apply for building permits. Pay your water bill online. Our departments
include planning and zoning, police, fire, parks and recreation, public works,
finance and community development. See the budget, ordinances and city services."""
SHOP = """Welcome to the online shopping store. Browse men's and women's fashion,
new arrivals, summer sale items, gift cards, accessories, shoes and apparel.
Add your favorite products to your cart and proceed to checkout. Enjoy free
shipping on orders above the minimum. Read our returns policy or contact our
customer service team for help tracking your order."""


class TestGovernment(unittest.TestCase):
    def test_separate_review_signal(self):
        town = score_government(TOWN)
        self.assertTrue(town["flag"])
        self.assertGreater(town["margin"], town["threshold"])
        self.assertFalse(score_government(SHOP)["flag"])
        self.assertEqual(
            town, score_government(TOWN + " mayor@example.gov https://example.com")
        )

    def test_abstain(self):
        for text in ("", "Home", "government " * 100, "Buy this domain " + TOWN):
            self.assertIsNone(score_government(text))
        self.assertIsNone(score_government_html(b""))
        with self.assertRaises(TypeError):
            score_government(None)
        with self.assertRaises(TypeError):
            score_government_html(TOWN)

    def test_html_matches_text(self):
        page = f"<html><body><script>{SHOP}</script><div hidden>{SHOP}</div><p>{TOWN}</p></body></html>"
        self.assertEqual(score_government_html(page.encode()), score_government(TOWN))


class TestInternational(unittest.TestCase):
    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            score_government(TOWN, model="unknown")
        with self.assertRaises(ValueError):
            score_government_html(b"", model="unknown")

    def test_keep_us_default(self):
        self.assertEqual(score_government(TOWN), score_government(TOWN, model="us"))

    def test_international_unicode(self):
        from unicodedata import normalize

        text = """Gemeinde und Bürgerservice. Öffnungszeiten des Rathauses und aktuelle
        Mitteilungen des Gemeinderates. Informationen für Bürgerinnen und Bürger.
        Anträge, Formulare und Gebühren. Aktuelle Nachrichten und Veranstaltungen.
        Die nächste öffentliche Sitzung findet am Montag statt."""
        result = score_government(text, model="international")
        self.assertIsNotNone(result)
        self.assertEqual(
            result, score_government(normalize("NFD", text), model="international")
        )
        page = f"<html><body><p>{text}</p><script>{SHOP}</script></body></html>"
        self.assertEqual(
            result, score_government_html(page.encode(), model="international")
        )
        self.assertEqual(
            result,
            score_government(
                text + " https://www.usa.gov/ mail@agency.gov", model="international"
            ),
        )

    def test_non_latin_input(self):
        page = """Община и местно самоуправление. Общински съвет и администрация.
        Електронни услуги за граждани и фирми. Решения на общински съвет.
        Обществени поръчки, новини, обяви и съобщения. Контакти и приемно време.
        Кмет на общината и заместник кметове."""
        self.assertIsNone(score_government(page, model="us"))
        self.assertIsNotNone(score_government(page, model="international"))
        self.assertIsNone(score_government("Община " * 250, model="international"))


class TestCaptureBoundaries(unittest.TestCase):
    def test_sentence_next_to_address(self):
        from piedomains.classify.government import clean_text

        for separator in ("。", "、", ""):
            with self.subTest(separator=separator):
                text = separator.join(
                    ("お問い合わせは", "https://example.org", "をご覧ください")
                )
                self.assertEqual(
                    clean_text(TOWN + " " + text, model="international"),
                    clean_text(
                        TOWN + " お問い合わせは をご覧ください", model="international"
                    ),
                )

    def test_utf8_cut_inside_character(self):
        text = "市役所からのお知らせ。住民票と各種証明書の申請。" + TOWN
        body = f"<html><body><p>{text}</p>".encode().ljust(1048575) + "日".encode()
        self.assertEqual(
            score_government_html(body, model="international"),
            score_government(text, model="international"),
        )

    def test_unicode_record(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from piedomains.training.government import _read_rows

        row = {"text": "a\u2028b\u0085c"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text(
                json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            self.assertEqual(_read_rows(path), [row])
