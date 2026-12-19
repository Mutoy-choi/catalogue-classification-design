"""Offline behavioral tests for the public reference. Run from repository root."""
import unittest

from src.catalogue_demo import demo_catalogue


class CatalogueTest(unittest.TestCase):
    def setUp(self):
        self.cat = demo_catalogue()

    def test_accept_literal_title(self):
        verdict, _, candidates, route = self.cat.run("Silicone Cover")
        self.assertEqual((verdict.status, verdict.leaf, route), ("ACCEPT", "a", "title"))
        self.assertIn("a", dict(candidates))

    def test_excluded_variant_is_not_accepted(self):
        verdict, *_ = self.cat.run("Silicone Cover includes battery")
        self.assertIsNone(verdict.leaf)
        self.assertEqual(verdict.status, "NEED_EVIDENCE")

    def test_supplied_detail_exclusion_overrides_title_accept(self):
        verdict, _, _, route = self.cat.run("Silicone Cover", "includes battery")
        self.assertEqual(route, "detail_retrieve")
        self.assertNotEqual(verdict.status, "ACCEPT")
        self.assertIsNone(verdict.leaf)

    def test_detail_rebuilds_candidates(self):
        verdict, title_ranking, rebuilt, route = self.cat.run("unknown", "replacement charging case")
        self.assertNotIn("b", dict(title_ranking))
        self.assertIn("b", dict(rebuilt))
        self.assertEqual((verdict.status, verdict.leaf, route), ("ACCEPT", "b", "detail_retrieve"))

    def test_no_match_has_no_forced_leaf(self):
        verdict, *_ = self.cat.run("unknown", "still unknown")
        self.assertEqual(verdict.status, "NO_MATCH")
        self.assertIsNone(verdict.leaf)

    def test_two_compatible_leaves_are_ambiguous(self):
        verdict, *_ = self.cat.run("silicone cover replacement charging case")
        self.assertEqual(verdict.status, "NEED_EVIDENCE")
        self.assertIsNone(verdict.leaf)

    def test_review_can_search_outside_original_candidates(self):
        self.assertNotIn("x", dict(self.cat.retrieve("silicone cover", 1)))
        self.assertEqual(self.cat.tree_search("headphones")[0]["id"], "x")
        self.assertEqual(self.cat.manual("x", "Verified package contents.").leaf, "x")

    def test_invalid_manual_choices(self):
        for leaf, note in [("root", "parent"), ("missing", "unknown"), ("x", "")]:
            with self.subTest(leaf=leaf):
                with self.assertRaises(ValueError):
                    self.cat.manual(leaf, note)


if __name__ == "__main__":
    unittest.main()
