from tars.core.scheduler import CronRegistry


async def test_register_adds_a_cron_job_without_starting_the_loop():
    registry = CronRegistry()

    async def noop() -> None:
        return None

    registry.register("test.job", noop, hour=6, minute=0)

    jobs = registry.get_jobs()
    assert len(jobs) == 1
    assert jobs[0].id == "test.job"
    assert jobs[0].func is noop


async def test_start_and_shutdown_do_not_fire_the_job_immediately():
    registry = CronRegistry()
    calls = 0

    async def bump() -> None:
        nonlocal calls
        calls += 1

    # A far-future trigger proves start and shutdown wire up cleanly without waiting on
    # a real wall-clock cron fire.
    registry.register("test.future", bump, year=2999)

    registry.start()
    registry.shutdown(wait=False)

    assert calls == 0
