from concurrent.futures import ThreadPoolExecutor

from omni_flow.deploy.launch import worker


def test_master_port_claim_retries_cross_interface_collision(monkeypatch):
    monkeypatch.setattr(worker, "_MASTER_PORT_CLAIMS", set())
    responses = iter(
        [
            ("10.0.0.1", "42467"),
            ("10.0.0.2", "42467"),
            ("10.0.0.2", "42468"),
        ]
    )
    exclusions = []

    def fetch(excluded_ports):
        exclusions.append(excluded_ports)
        return next(responses)

    assert worker._claim_master_addr_port(fetch) == ("10.0.0.1", "42467")
    assert worker._claim_master_addr_port(fetch) == ("10.0.0.2", "42468")
    assert exclusions == [(), (42467,), (42467,)]


def test_master_port_claim_is_atomic_between_parallel_roles(monkeypatch):
    monkeypatch.setattr(worker, "_MASTER_PORT_CLAIMS", set())

    def fetch(excluded_ports):
        port = 41001
        excluded = set(excluded_ports)
        while port in excluded:
            port += 1
        return "10.0.0.1", str(port)

    with ThreadPoolExecutor(max_workers=8) as pool:
        claimed = list(pool.map(lambda _: worker._claim_master_addr_port(fetch), range(8)))

    ports = [int(port) for _, port in claimed]
    assert len(set(ports)) == 8
    assert sorted(ports) == list(range(41001, 41009))
