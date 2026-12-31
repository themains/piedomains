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
