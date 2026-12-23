"""The ``block_names`` product: the name of every BLOCK test case LSSTCam has observed.

Observing blocks appear in ConsDB as ``science_program`` values such as ``BLOCK-T539`` or
``BLOCK-T539_hexapods``; their names (``"ASCT-008 DOFs Degeneracy Test"``) live in the
Zephyr Scale test-case manager. Each build is one text file, ``test_block_names.txt``, one
``<program>: <name>`` line per program, sorted. A build keeps every name of the build before
it and lays the names resolved this time over them, so a lookup that fails never loses a
name. Read it through `reader`::

    from rubinwork.products.block_names import reader
    names = reader.load()             # {"BLOCK-T157": "CLT-001 Closed Loop ...", ...}

Build (needs ConsDB and a Zephyr Scale token in ``~/.lsst/zephyr_token``)::

    python -m rubinwork.products.block_names.builders.build --variant v1
"""
