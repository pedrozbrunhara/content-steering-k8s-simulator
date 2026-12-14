from test_client_scope import decision, report


def test_every_model_update_is_logged_with_its_context(services):
    client, telemetry_client, store = services
    store.register_session("run", "a", strategy="linucb")
    _, token = decision(client)
    event = dict(report(token, duration=250), bl=6000, br=2500, mtp=12000, ttfb=40)
    assert store.record_cmcd_event(event) == "learned"
    assert store.record_cmcd_event(event) == "already_observed"  # duplicates are not logged
    (record,) = store.get_learning_log("run")["records"]
    assert record["sid"] == "a" and record["pathway"] == "cdn-1" and record["decision_id"] == token
    assert record["ttlb"] == 250 and record["ttfb"] == 40 and record["bl"] == 6000
    assert record["br"] == 2500 and record["mtp"] == 12000 and record["rc"] == 200
    assert record["context"] == record["decision_context"] == [1.0, 0.0]
    assert record["bs"] is False and record["segment"] is None  # test URL is not a packaged segment
    assert abs(record["reward"] - 4000 / (4000 + 5 * 250)) < 1e-9
    assert record["reward_mode"] == "ttlb" and "qoe" not in record


def test_learning_log_pages_through_the_endpoint(services):
    client, telemetry_client, store = services
    store.register_session("run", "a", strategy="ucb1")
    _, token = decision(client)
    for sequence in range(5):
        assert store.record_cmcd_event(report(token, sequence=sequence)) == "learned"
    seen, after = [], "-"
    while True:
        page = telemetry_client.get(f"/v1/learning/run?count=2&after={after}").get_json()
        seen += [r["sn"] for r in page["records"]]
        if not page["next"]:
            break
        after = page["next"]
    assert seen == [0, 1, 2, 3, 4]
    assert telemetry_client.get("/v1/learning/run?after=bad").status_code == 400
    assert telemetry_client.get("/v1/learning/unknown").get_json() == {"records": [], "next": None}


def test_observation_only_events_are_not_logged(services):
    _, _, store = services
    store.register_session("run", "a", strategy="ucb1")
    store.record_cmcd_event(dict(e="ps", sid="a", ts=1, sta="p"))
    assert store.get_learning_log("run")["records"] == []


def test_log_cleans_ttfb_and_names_the_segment(services):
    client, _, store = services
    store.register_session("run", "a", strategy="ucb1")
    _, token = decision(client)
    url = ("https://cdn-2.default.svc.cluster.local/Eldorado/4sec/avc/chunk-stream1-00012.m4s"
           f"?cs_decision={token}")
    event = dict(report(token, pathway="cdn-2", duration=300), url=url, ttfb=1797102863123, bs=True)
    assert store.record_cmcd_event(event) == "learned"
    (record,) = store.get_learning_log("run")["records"]
    assert record["ttfb"] is None and record["bs"] is True
    assert record["segment"] == 12 and record["representation"] == 1 and record["pathway"] == "cdn-2"
