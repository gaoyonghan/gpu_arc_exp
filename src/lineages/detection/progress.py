"""Report completed detection batches to the terminal or log."""
from time import monotonic


class InferenceProgress:
    def __init__(self, model_id, total):
        self.model_id = model_id
        self.total = total
        self.next_report_at = 0.0
        self.report(0)

    def update(self, completed):
        now = monotonic()
        if completed == self.total or now >= self.next_report_at:
            self.report(completed)
            self.next_report_at = now + 5.0

    def report(self, completed):
        print(
            f"Inference progress [{self.model_id}]: "
            f"{completed}/{self.total} images ({100 * completed / self.total:.1f}%)",
            flush=True,
        )
