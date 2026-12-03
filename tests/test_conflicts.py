"""Model-pair conflicts in the ledger: a cold model is never placed next to a model the server will not keep with it."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lsched.inventory import from_sim
from lsched.ledger import Ledger
from lsched.spec import JobSpec


def spec(model, mb, name=None):
    return JobSpec(name=name or model, command=["true"], model=model, model_vram_mb=mb, ram_mb=1)


class ConflictTests(unittest.TestCase):
    def ledger(self, conflicts=()):
        L = Ledger(from_sim("cpus=4,ram=16000,vram=16384"), 150)
        for c in conflicts:
            L.add_conflict(*c)
        return L

    def test_without_a_conflict_the_pair_shares_the_card(self):
        L = self.ledger()
        L.commit(1, spec("a", 9000), L.plan(spec("a", 9000)), 0.0)
        pl = L.plan(spec("b", 4500))
        self.assertIsNotNone(pl)
        self.assertEqual(pl.evict, [])

    def test_a_busy_conflicting_model_blocks_the_gpu(self):
        L = self.ledger([("a", "b")])
        L.commit(1, spec("a", 9000), L.plan(spec("a", 9000)), 0.0)
        self.assertIsNone(L.plan(spec("b", 4500)))

    def test_an_idle_conflicting_model_is_evicted_even_though_there_is_room(self):
        L = self.ledger([("a", "b")])
        L.commit(1, spec("a", 9000), L.plan(spec("a", 9000)), 0.0)
        L.release(1, 1.0)
        pl = L.plan(spec("b", 4500))
        self.assertEqual(pl.evict, [(0, "a")])
        L.commit(2, spec("b", 4500), pl, 2.0)
        self.assertEqual(set(L.models[0]), {"b"})

    def test_only_the_conflicting_pair_is_affected(self):
        L = self.ledger([("a", "b")])
        L.commit(1, spec("a", 9000), L.plan(spec("a", 9000)), 0.0)
        pl = L.plan(spec("c", 1300))
        self.assertIsNotNone(pl)
        self.assertEqual(pl.evict, [])

    def test_a_warm_model_is_not_evicted_by_its_own_conflict_entry(self):
        L = self.ledger([("a", "b")])
        L.commit(1, spec("a", 9000), L.plan(spec("a", 9000)), 0.0)
        pl = L.plan(spec("a", 9000, "again"))
        self.assertTrue(pl.warm)
        self.assertEqual(pl.evict, [])

    def test_names_with_and_without_the_implicit_tag_match(self):
        L = self.ledger([("mistral-nemo", "qwen2.5:14b")])
        L.commit(1, spec("mistral-nemo:latest", 7000), L.plan(spec("mistral-nemo:latest", 7000)), 0.0)
        self.assertIsNone(L.plan(spec("qwen2.5:14b", 9000)))
        self.assertEqual(L.canon("mistral-nemo"), "mistral-nemo:latest")

    def test_conflict_eviction_and_space_eviction_combine(self):
        L = self.ledger([("a", "b")])
        for i, (n, mb) in enumerate((("a", 3000), ("c", 7000), ("d", 3000)), 1):
            L.commit(i, spec(n, mb), L.plan(spec(n, mb)), float(i))
            L.release(i, float(i))
        pl = L.plan(spec("b", 8000))                   # must evict a (conflict); the rest only as far as space needs
        names = {n for _, n in pl.evict}
        self.assertIn("a", names)
        self.assertLessEqual(len(names), 2)

    def test_add_conflict_reports_new_and_snapshot_lists_it(self):
        L = self.ledger()
        self.assertTrue(L.add_conflict("a", "b"))
        self.assertFalse(L.add_conflict("b:latest", "a:latest"))
        self.assertFalse(L.add_conflict("a", "a"))
        self.assertEqual(L.snapshot()["conflicts"], [["a:latest", "b:latest"]])

    def test_clone_keeps_conflicts(self):
        L = self.ledger([("a", "b")])
        self.assertEqual(L.clone().conflicts, L.conflicts)


class DirectedConflictTests(unittest.TestCase):
    """big (14B) loaded after small (7B) drops the small one; small loaded beside an already loaded big is kept."""

    def ledger(self):
        L = Ledger(from_sim("cpus=4,ram=16000,vram=16384"), 150)
        self.assertTrue(L.add_conflict("small", "big", newcomer="big"))
        return L

    def test_the_harmless_order_may_share_the_card(self):
        L = self.ledger()
        L.commit(1, spec("big", 9000), L.plan(spec("big", 9000)), 0.0)         # big is resident and busy
        pl = L.plan(spec("small", 4500))
        self.assertIsNotNone(pl)
        self.assertEqual(pl.evict, [])
        L.commit(2, spec("small", 4500), pl, 1.0)
        self.assertEqual(set(L.models[0]), {"big", "small"})

    def test_the_harmful_order_is_refused_while_the_other_is_busy(self):
        L = self.ledger()
        L.commit(1, spec("small", 4500), L.plan(spec("small", 4500)), 0.0)
        self.assertIsNone(L.plan(spec("big", 9000)))

    def test_the_harmful_order_evicts_an_idle_resident_even_with_room(self):
        L = self.ledger()
        L.commit(1, spec("small", 3000), L.plan(spec("small", 3000)), 0.0)
        L.release(1, 1.0)
        pl = L.plan(spec("big", 9000))
        self.assertEqual(pl.evict, [(0, "small")])

    def test_a_warm_big_model_is_not_evicted_for_the_small_one(self):
        L = self.ledger()
        L.commit(1, spec("big", 9000), L.plan(spec("big", 9000)), 0.0)
        L.release(1, 1.0)                                                       # idle, but warm: it stays
        pl = L.plan(spec("small", 4500))
        self.assertEqual(pl.evict, [])

    def test_symmetric_rule_replaces_directed_and_reports_new_only_once(self):
        L = self.ledger()
        self.assertFalse(L.add_conflict("big", "small", newcomer="big"))
        self.assertTrue(L.add_conflict("big", "small"))                        # both orders now
        self.assertEqual(L.directed, set())
        self.assertFalse(L.add_conflict("small", "big", newcomer="big"))       # already covered
        L.commit(1, spec("big", 9000), L.plan(spec("big", 9000)), 0.0)
        self.assertIsNone(L.plan(spec("small", 4500)))

    def test_snapshot_and_clone_keep_the_direction(self):
        L = self.ledger()
        self.assertEqual(L.snapshot()["directed_conflicts"], [["small:latest", "big:latest"]])
        self.assertEqual(L.clone().directed, L.directed)
        self.assertFalse(L.add_conflict("a", "b", newcomer="c"))               # newcomer must be one of the two


if __name__ == "__main__":
    unittest.main()
