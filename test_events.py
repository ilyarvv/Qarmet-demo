import unittest

from run_demo import aggregate, evaluate


def frame(label=None):
    if label in {"glare", "offline"}:
        return {"status": label, "boxes": []}
    if label:
        return {"status": "suspect", "boxes": [{"label": label}]}
    return {"status": "ok", "boxes": []}


class EventTests(unittest.TestCase):
    def test_single_frame_is_not_an_event(self):
        self.assertEqual(aggregate([frame("scratch"), frame(), frame()], 12), [])

    def test_consecutive_frames_count_as_one(self):
        events = aggregate([frame("scratch")] * 20, 12)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["confirmed_frame"], 2)

    def test_bad_signal_is_not_a_defect(self):
        quality = [{"status": "offline", "boxes": [{"label": "scratch"}]}]
        self.assertEqual([e["label"] for e in aggregate(quality * 5, 12)], ["offline"])

    def test_duplicates_and_misses(self):
        clip = [frame("scratch")] * 5 + [frame()] * 5 + [frame("scratch")] * 5 + [frame()] * 10
        scenes = [{"label": "scratch", "start": 0, "end": 18},
                  {"label": "pits", "start": 19, "end": 25}]
        m = evaluate(aggregate(clip, 12), scenes, 12)["defects"]
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
