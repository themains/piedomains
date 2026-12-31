piedomains package
==================

The modules follow the pipeline: an input becomes a URL, the URL is fetched, the page
is reduced to what the models read, and the models classify it.

Subpackages
-----------

.. toctree::
   :maxdepth: 4

   piedomains.llm

Input
-----

piedomains.urls module
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.urls
   :members:
   :show-inheritance:
   :undoc-members:

Fetching
--------

piedomains.fetch module
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.fetch
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.fetch.content\_checks module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.fetch.content_checks
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.fetch.consent module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.fetch.consent
   :members:
   :show-inheritance:
   :undoc-members:

Collection
----------

piedomains.collection module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.collection
   :members:
   :show-inheritance:
   :undoc-members:

Extraction
----------

piedomains.extract.text module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.extract.text
   :members:
   :show-inheritance:
   :undoc-members:

Classification
--------------

piedomains.classify.government module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.classify.government
   :members: GovernmentScore, score_government, score_government_html

piedomains.classify.text module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.classify.text
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.classify.image module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.classify.image
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.classify.constants module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.classify.constants
   :members:
   :show-inheritance:
   :undoc-members:

Running and reporting
---------------------

piedomains.api module
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.api
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.cli module
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.cli
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.config module
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.config
   :members:
   :show-inheritance:
   :undoc-members:

piedomains.logs module
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: piedomains.logs
   :members:
   :show-inheritance:
   :undoc-members:

Module contents
---------------

.. automodule:: piedomains
   :members:
   :show-inheritance:
   :undoc-members:
