import threading

from cppn_studio.app.worker import BACKGROUND, FAST, Worker


def test_waiting_jobs_run_by_priority_then_in_order():
    worker, held, gate, order = Worker(), threading.Event(), threading.Event(), []
    worker.submit(lambda: held.set() or gate.wait(5))
    assert held.wait(5)  # the worker is busy before anything else is queued
    worker.submit(lambda: order.append("background"), priority=BACKGROUND)
    worker.submit(lambda: order.append("render 1"))
    worker.submit(lambda: order.append("fast"), priority=FAST)
    worker.submit(lambda: order.append("render 2"))
    last = worker.submit(lambda: order.append("edit"), command=True)
    assert worker.commands_pending == 1
    gate.set()
    last.result(5)
    worker.submit(lambda: None, priority=BACKGROUND).result(5)
    assert order == ["edit", "fast", "render 1", "render 2", "background"] and worker.commands_pending == 0
    worker.stop()


def test_a_running_job_can_let_waiting_edits_run():
    worker, order = Worker(), []
    started, queued = threading.Event(), threading.Event()

    def long_job():
        started.set()
        queued.wait(5)
        order.append("job starts yielding")
        worker.run_commands()
        order.append("job continues")

    job = worker.submit(long_job)
    started.wait(5)
    edit = worker.submit(lambda: order.append("edit") or "done", command=True)
    worker.submit(lambda: order.append("render"))
    queued.set()
    job.result(5)
    assert edit.result(5) == "done"
    assert order[:3] == ["job starts yielding", "edit", "job continues"]
    worker.stop()


def test_a_failing_job_reports_through_its_future_and_the_worker_carries_on():
    worker = Worker()
    bad = worker.submit(lambda: 1 / 0)
    assert isinstance(bad.exception(5), ZeroDivisionError)
    assert worker.submit(lambda: 7).result(5) == 7
    worker.stop()


def test_edits_let_through_by_a_render_do_not_run_in_its_no_gradients_mode():
    """A render computes in inference mode. A network built by an edit that ran in the middle of
    one would hold weights that can never be trained."""
    import torch

    worker = Worker()
    seen = {}

    def render():
        with torch.inference_mode():
            worker.submit(lambda: seen.update(inference=torch.is_inference_mode_enabled(), grad=torch.is_grad_enabled()), command=True)
            worker.run_commands()

    worker.submit(render).result(timeout=5)
    worker.stop()
    assert seen == {"inference": False, "grad": True}


def test_pictures_drawn_during_an_edit_do_not_let_other_edits_in():
    """A long edit (a merge) draws waiting pictures as it goes; the edits behind it wait for it to end."""
    worker, order = Worker(), []

    def picture():
        worker.submit(lambda: order.append("later edit"), command=True)
        worker.run_commands()
        order.append("picture")

    def edit():
        worker.submit(picture)
        worker.run_waiting(edits=False)
        order.append("edit done")

    worker.submit(edit, command=True).result(5)
    worker.submit(lambda: None, priority=BACKGROUND).result(5)
    worker.stop()
    assert order == ["picture", "edit done", "later edit"]
