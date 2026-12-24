import json

from sqlalchemy import create_engine, text

from app import knowledge


def _engine():
    return create_engine("sqlite://")


def test_missing_tables_give_empty_list():
    with _engine().connect() as conn:
        assert knowledge.load_algorithms(conn) == []
        assert knowledge.load_documents(conn) == []


def test_load_documents_returns_ordered_rows():
    eng = _engine()
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE documents (id INTEGER PRIMARY KEY, title TEXT, category TEXT,"
                          " source_file TEXT, content TEXT, created_at TEXT)"))
        conn.execute(text("INSERT INTO documents VALUES"
                          " (2, 'Guide LLM', 'E1_REFERENCE_COMPLETE', 'guide.md', '# Guide\\nTexte', '2026-12-18T10:00:00+00:00'),"
                          " (1, 'Profilage', 'E1_ALGORITHMS_DOCS', 'prof.md', '# Profilage\\nContenu', '2026-12-18T09:00:00+00:00')"))
    with eng.connect() as conn:
        docs = knowledge.load_documents(conn)
    assert [d["title"] for d in docs] == ["Profilage", "Guide LLM"]
    assert docs[0]["source_file"] == "prof.md"
    assert docs[1]["content"].startswith("# Guide")


def test_algorithms_with_their_test_cases_and_nan_string():
    eng = _engine()
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE algorithms (id INTEGER PRIMARY KEY, name TEXT, category TEXT, description TEXT,"
                          " formula TEXT, assumptions TEXT, limitations TEXT, implementation_status TEXT,"
                          " python_module TEXT, python_function TEXT)"))
        conn.execute(text("CREATE TABLE test_cases (id INTEGER PRIMARY KEY, algorithm_id INTEGER, test_name TEXT,"
                          " test_category TEXT, input_data TEXT, expected_result TEXT, tolerance_absolute REAL,"
                          " tolerance_relative REAL, reference_source TEXT, difficulty TEXT, enabled BOOLEAN)"))
        conn.execute(text("INSERT INTO algorithms VALUES (1,'Pearson','Corrélation','d','r=…','h','l','IMPLEMENTED',NULL,NULL),"
                          " (2,'ACP','Réduction','d','X=USV','','','THEORETICAL_REFERENCE',NULL,NULL)"))
        conn.execute(text("INSERT INTO test_cases VALUES (1,1,'constante','edge',:i,:e,1e-9,1e-6,'','normal',1),"
                          " (2,99,'orphelin','edge','{}','1',0,0,'','normal',1)"),
                     {"i": json.dumps({"x": [1, 1]}), "e": json.dumps("NaN")})
    with eng.connect() as conn:
        algos = knowledge.load_algorithms(conn)
    assert [a["name"] for a in algos[:2]] == ["Pearson", "ACP"]
    assert [a["id"] for a in algos[2:]] == [9001, 9002]  # built-in entries the loaded base does not document
    pearson, acp = algos[:2]
    assert pearson["test_cases"][0]["expected_result"] == "NaN"
    assert pearson["test_cases"][0]["input_data"] == {"x": [1, 1]}
    assert pearson["test_cases"][0]["enabled"] is True
    assert acp["test_cases"] == []
    assert len(pearson["test_cases"]) == 1  # the orphan case (algorithm 99) is ignored


def test_algorithms_without_test_cases_table():
    eng = _engine()
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE algorithms (id INTEGER PRIMARY KEY, name TEXT, category TEXT, description TEXT,"
                          " formula TEXT, assumptions TEXT, limitations TEXT, implementation_status TEXT,"
                          " python_module TEXT, python_function TEXT)"))
        conn.execute(text("INSERT INTO algorithms VALUES (1,'A','c','d','f','','','EXTENSION',NULL,NULL)"))
    with eng.connect() as conn:
        assert knowledge.load_algorithms(conn)[0]["test_cases"] == []


def test_already_decoded_nan_string_is_not_parsed_again():
    # Postgres returns jsonb decoded: the stored JSON string "NaN" arrives as the str "NaN" and must stay one.
    assert knowledge._json("NaN", raw=False) == "NaN"
    assert knowledge._json('"NaN"', raw=True) == "NaN"
