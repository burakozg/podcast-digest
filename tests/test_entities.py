"""Entity and trend tracking (roadmap D2).

Tier-1 has been extracting named things all along and nothing read them back.
One episode saying "Volt Typhoon" is a detail; six episodes across four shows
saying it over five months is a story, and no per-episode artefact shows that.

The tests that carry the most weight are the canonicalisation ones. Over-merging
is the dangerous error: it fuses two unrelated things into one timeline that
reads as evidence, and nothing downstream can tell.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import FakeLLM, make_episode, make_settings

from podcast_agent.db import MemoryStore
from podcast_agent.entities import (
    TOPIC_NAMES_DOC_ID,
    Entity,
    aggregate,
    canonical,
    display_name,
    rank,
    resolve_note_names,
    timeline,
    write_entity_notes,
)
from podcast_agent.entities import _adopt as adopt_existing_filename
from podcast_agent.main import build_app
from podcast_agent.migrate import seed_topic_note_names
from podcast_agent.state import EpisodeStatus

S = EpisodeStatus


def episode(guid: str, entities: list[str], *, month: int = 6, show: str = "Test Show"):
    return make_episode(
        guid=guid,
        podcast_name=show,
        status=S.READY_FOR_DIGEST,
        published_at=datetime(2026, month, 15, tzinfo=UTC),
        tier1={"relevance_score": 8, "summary_md": "s", "entities": entities},
    )


class TestCanonicalisation:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("Volt Typhoon", "volt typhoon"),
            ("Volt  Typhoon", "Volt Typhoon"),
            ("Mandiant", "Mandiant Inc."),
            ("The Shadow Brokers", "Shadow Brokers"),
            ("Modbus.", "Modbus"),
            # Aliased explicitly: an internal space is not noise `canonical`
            # strips on its own, so these two would otherwise stay two
            # entities — see homelab's vault-doctor.py, which is what found
            # them already split into two topic notes.
            ("Hugging Face", "HuggingFace"),
            ("Shiny Hunters", "ShinyHunters"),
            ("Threat Locker", "ThreatLocker"),
            ("DEF CON", "DEFCON"),
        ],
    )
    def test_spellings_of_one_thing_agree(self, a: str, b: str) -> None:
        assert canonical(a) == canonical(b)

    @pytest.mark.parametrize(
        "written",
        ["CVE-2026-1234", "cve 2026 1234", "CVE_2026_1234", "cve-2026-1234"],
    )
    def test_cve_identifiers_have_one_form(self, written: str) -> None:
        assert canonical(written) == "cve-2026-1234"

    def test_leading_zeros_are_insignificant(self) -> None:
        """CVE-2026-01234 and CVE-2026-1234 are the same advisory."""
        assert canonical("CVE-2026-01234") == canonical("CVE-2026-1234")

    def test_a_four_digit_id_keeps_its_zeros(self) -> None:
        """CVE-2026-0001 is written that way and must round-trip."""
        assert canonical("CVE-2026-0001") == "cve-2026-0001"

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("Volt Typhoon", "Salt Typhoon"),
            ("CVE-2026-1234", "CVE-2026-1235"),
            ("Purview", "Purview DSPM"),
            ("Sentinel", "Sentinel One"),
        ],
    )
    def test_different_things_stay_different(self, a: str, b: str) -> None:
        """Over-merging fuses two timelines into one that reads as evidence."""
        assert canonical(a) != canonical(b)

    def test_empty_input_has_no_key(self) -> None:
        assert canonical("  ") == ""
        assert canonical(" . , ") == ""

    def test_the_shown_spelling_is_the_common_one(self) -> None:
        assert display_name({"Volt Typhoon": 5, "volt typhoon": 1}) == "Volt Typhoon"

    def test_ties_prefer_the_more_informative_form(self) -> None:
        assert display_name({"Volt": 2, "Volt Typhoon": 2}) == "Volt Typhoon"


class TestAggregation:
    async def test_mentions_are_counted_across_episodes(self, store: MemoryStore) -> None:
        store.seed(
            episode("a", ["Volt Typhoon", "Modbus"]),
            episode("b", ["volt typhoon"]),
        )
        found = await aggregate(store)
        assert found[canonical("Volt Typhoon")].mentions == 2
        assert found[canonical("Modbus")].mentions == 1

    async def test_one_episode_counts_once_however_it_spells_it(self, store: MemoryStore) -> None:
        """Otherwise a model listing both spellings doubles its own evidence."""
        store.seed(episode("a", ["Volt Typhoon", "volt typhoon", "VOLT TYPHOON"]))
        assert (await aggregate(store))[canonical("Volt Typhoon")].mentions == 1

    async def test_shows_are_tracked_separately_from_mentions(self, store: MemoryStore) -> None:
        """Agreement across independent shows is the stronger signal."""
        store.seed(
            episode("a", ["Volt Typhoon"], show="Risky Business"),
            episode("b", ["Volt Typhoon"], show="Risky Business"),
            episode("c", ["Volt Typhoon"], show="Darknet Diaries"),
        )
        entity = (await aggregate(store))[canonical("Volt Typhoon")]
        assert entity.mentions == 3
        assert entity.shows == {"Risky Business", "Darknet Diaries"}

    async def test_first_and_last_seen_bound_the_story(self, store: MemoryStore) -> None:
        store.seed(
            episode("a", ["Volt Typhoon"], month=3),
            episode("b", ["Volt Typhoon"], month=7),
        )
        entity = (await aggregate(store))[canonical("Volt Typhoon")]
        assert entity.first_seen[:7] == "2026-03"
        assert entity.last_seen[:7] == "2026-07"

    async def test_episodes_without_a_summary_contribute_nothing(self, store: MemoryStore) -> None:
        """Entities come from the Tier-1 pass; a dropped episode never had one."""
        store.seed(make_episode(guid="dropped", status=S.DROPPED, tier0={"relevance_guess": 1}))
        assert await aggregate(store) == {}

    async def test_a_sentence_fragment_is_ignored(self, store: MemoryStore) -> None:
        """It would never match anything else, and poisons the index."""
        store.seed(episode("a", ["x" * 200, "Modbus"]))
        found = await aggregate(store)
        assert set(found) == {canonical("Modbus")}

    async def test_a_window_can_be_applied(self, store: MemoryStore) -> None:
        store.seed(
            episode("old", ["Volt Typhoon"], month=1),
            episode("new", ["Volt Typhoon"], month=7),
        )
        found = await aggregate(store, since="2026-06-01T00:00:00+00:00")
        assert found[canonical("Volt Typhoon")].mentions == 1


class TestRanking:
    def _entities(self, store: MemoryStore) -> None:
        store.seed(
            episode("a", ["Volt Typhoon", "Modbus"], show="A"),
            episode("b", ["Volt Typhoon"], show="B"),
            episode("c", ["Volt Typhoon"], show="C"),
            episode("d", ["Kerberos"], show="A"),
        )

    async def test_most_discussed_first(self, store: MemoryStore) -> None:
        self._entities(store)
        ranked = rank(await aggregate(store), min_mentions=1)
        assert ranked[0].name == "Volt Typhoon"

    async def test_single_mentions_are_excluded_by_default(self, store: MemoryStore) -> None:
        """A vault of four thousand single-use notes is a worse graph than none."""
        self._entities(store)
        assert {e.name for e in rank(await aggregate(store))} == {"Volt Typhoon"}

    async def test_the_threshold_is_adjustable(self, store: MemoryStore) -> None:
        self._entities(store)
        assert len(rank(await aggregate(store), min_mentions=1)) == 3

    async def test_the_monthly_shape_is_reported(self, store: MemoryStore) -> None:
        store.seed(
            episode("a", ["Volt Typhoon"], month=3),
            episode("b", ["Volt Typhoon"], month=3),
            episode("c", ["Volt Typhoon"], month=5),
        )
        entity = (await aggregate(store))[canonical("Volt Typhoon")]
        assert timeline(entity) == [
            {"month": "2026-03", "mentions": 2},
            {"month": "2026-05", "mentions": 1},
        ]


class TestObsidianNotes:
    async def test_a_note_is_written_per_entity(self, tmp_path: Path, store: MemoryStore) -> None:
        settings = make_settings(tmp_path)
        store.seed(episode("a", ["Volt Typhoon"]), episode("b", ["Volt Typhoon"]))
        ranked = rank(await aggregate(store))
        written = await write_entity_notes(store, settings, ranked)

        assert written == ["entities/volt-typhoon.md"]
        text = (settings.output.digest_dir / written[0]).read_text()
        assert "# Volt Typhoon" in text
        # The note is shared property now: this writer owns one marked region
        # and its own prefixed keys, nothing else. See podcast_agent/notes.py.
        assert "type: topic" in text
        assert "podcasts_mentions: 2" in text
        assert "## From podcasts" in text
        assert text.count("<!-- begin:podcast-digest -->") == 1
        assert "2 episodes across 1 show" in text

    async def test_the_note_links_the_week_an_episode_appeared_in(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        """Wikilinks are what give the graph view edges to draw."""
        settings = make_settings(tmp_path)
        doc = episode("a", ["Volt Typhoon"])
        doc["digest_id"] = "digest:2026-W31"
        store.seed(doc, episode("b", ["Volt Typhoon"]))
        ranked = rank(await aggregate(store))
        written = await write_entity_notes(
            store, settings, ranked, week_of={"digest:2026-W31": "2026-W31"}
        )
        assert (
            "[[podcast-digest-2026-W31]]" in (settings.output.digest_dir / written[0]).read_text()
        )

    async def test_notes_are_rewritten_not_appended(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        """A stale line is worse than a rebuilt file: the reader cannot tell."""
        settings = make_settings(tmp_path)
        store.seed(episode("a", ["Volt Typhoon"]), episode("b", ["Volt Typhoon"]))
        ranked = rank(await aggregate(store))
        await write_entity_notes(store, settings, ranked)
        await write_entity_notes(store, settings, ranked)
        text = (settings.output.digest_dir / "entities/volt-typhoon.md").read_text()
        assert text.count("# Volt Typhoon") == 1

    async def test_notes_live_beside_the_digests_not_in_work_dir(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        """They are output the vault syncs, not derived scratch."""
        settings = make_settings(tmp_path)
        store.seed(episode("a", ["Volt Typhoon"]), episode("b", ["Volt Typhoon"]))
        await write_entity_notes(store, settings, rank(await aggregate(store)))
        assert (settings.output.digest_dir / "entities").is_dir()

    async def test_a_hostile_entity_name_cannot_escape_its_line(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        """Entity strings are model output over an untrusted transcript (§10.2)."""
        settings = make_settings(tmp_path)
        nasty = "Evil](http://x) [click"
        store.seed(episode("a", [nasty]), episode("b", [nasty]))
        written = await write_entity_notes(store, settings, rank(await aggregate(store)))
        text = (settings.output.digest_dir / written[0]).read_text()
        heading = next(line for line in text.splitlines() if line.startswith("# "))
        # Every bracket that could close a link is escaped, so the heading
        # renders as the literal text rather than as a link someone can click.
        assert heading.count("](") == heading.count("\\](")
        assert "\\[" in heading
        # And the frontmatter stays parseable YAML rather than raw brackets.
        # `title:` since the note became shared property — the key names the note
        # as a whole rather than this writer's view of it.
        title_line = next(line for line in text.splitlines() if line.startswith("title:"))
        assert title_line.startswith('title: "')


class TestApi:
    def _client(self, tmp_path, store: MemoryStore) -> TestClient:
        return TestClient(build_app(make_settings(tmp_path), store=store, llm=FakeLLM()))

    def _seed(self, store: MemoryStore) -> None:
        store.seed(
            episode("a", ["Volt Typhoon", "Modbus"], show="A"),
            episode("b", ["volt typhoon"], show="B"),
        )

    def test_listing_ranks_by_mentions(self, tmp_path, store: MemoryStore) -> None:
        self._seed(store)
        with self._client(tmp_path, store) as client:
            body = client.get("/api/v1/entities").json()
        assert body["entities"][0]["name"] == "Volt Typhoon"
        assert body["entities"][0]["show_count"] == 2

    def test_one_entity_carries_its_episodes_and_timeline(
        self, tmp_path, store: MemoryStore
    ) -> None:
        self._seed(store)
        with self._client(tmp_path, store) as client:
            body = client.get("/api/v1/entities/Volt%20Typhoon").json()
        assert len(body["episodes"]) == 2
        assert body["timeline"]

    def test_an_entity_can_be_looked_up_by_any_spelling(self, tmp_path, store: MemoryStore) -> None:
        self._seed(store)
        with self._client(tmp_path, store) as client:
            assert client.get("/api/v1/entities/volt%20typhoon").status_code == 200

    def test_an_unknown_entity_is_404(self, tmp_path, store: MemoryStore) -> None:
        self._seed(store)
        with self._client(tmp_path, store) as client:
            assert client.get("/api/v1/entities/nothing").status_code == 404

    def test_notes_can_be_written_from_the_api(self, tmp_path, store: MemoryStore) -> None:
        self._seed(store)
        with self._client(tmp_path, store) as client:
            body = client.post("/api/v1/entities/notes?min_mentions=2").json()
        assert body["written"] == 1

    def test_the_default_threshold_is_the_configured_one(
        self, tmp_path, store: MemoryStore
    ) -> None:
        """Not `DEFAULT_MIN_MENTIONS`, which answers a different question.

        That constant is the floor for *reporting* an entity; writing a file into
        somebody's vault deserves a higher bar, and the endpoint has to use the
        same one as the Friday job or a manual call silently rebuilds the vault
        at a different size. The two-mention fixture below is under the default,
        so nothing is written without an explicit override.
        """
        self._seed(store)
        with self._client(tmp_path, store) as client:
            body = client.post("/api/v1/entities/notes").json()
        assert body["min_mentions"] == 8
        assert body["written"] == 0


class TestEpisodeNotesLinkBack:
    def test_the_template_uses_wikilinks(self) -> None:
        """Edges from both ends, or the graph view has nothing to draw."""
        template = (
            Path(__file__).parent.parent / "podcast_agent/digest/templates/episode.md.j2"
        ).read_text()
        assert "e.entity_links" in template

    def test_the_weekly_digest_keeps_plain_text(self) -> None:
        """It is read top to bottom, not navigated."""
        template = (
            Path(__file__).parent.parent / "podcast_agent/digest/templates/digest.md.j2"
        ).read_text()
        assert "entity_links" not in template

    def test_the_view_builds_them(self, tmp_path: Path) -> None:
        """Looked up by canonical key, path-qualified to the topics folder —
        never re-slugified from this episode's own spelling of the name."""
        from podcast_agent.digest.generate import BASIS_LABELS, summary_view

        view = summary_view(
            make_settings(tmp_path),
            episode("a", ["Volt Typhoon"]),
            BASIS_LABELS,
            topic_of={"volt typhoon": "volt-typhoon"},
        )
        assert view["entity_links"] == ["[[99 topics/volt-typhoon|Volt Typhoon]]"]

    def test_an_entity_with_no_topic_page_is_plain_text(self, tmp_path: Path) -> None:
        """Below `entities.DEFAULT_MIN_MENTIONS` there is no page yet — linking
        anyway is what used to create an empty stub note at the vault root the
        moment anyone followed the link."""
        from podcast_agent.digest.generate import BASIS_LABELS, summary_view

        view = summary_view(
            make_settings(tmp_path),
            episode("a", ["Volt Typhoon"]),
            BASIS_LABELS,
            topic_of={},
        )
        assert view["entity_links"] == ["Volt Typhoon"]


class TestItReadsRatherThanWrites:
    async def test_aggregating_does_not_touch_an_episode(self, store: MemoryStore) -> None:
        """Nothing here calls a model or mutates the corpus it reads."""
        store.seed(episode("a", ["Volt Typhoon"]))
        before = store.docs_of_type("episode")
        await aggregate(store)
        assert store.docs_of_type("episode") == before


class TestATopicNoteKeepsItsFilename:
    """`display_name` is a moving value; a filename must not be.

    Surfaces accumulate as the corpus grows, so the most common spelling
    changes — "Fortinet" until "Fortinet Inc." draws level, then the longer one
    wins the tiebreak. `canonical` folds the two, so the *key* is stable and the
    aggregation stays correct; only the filename moves.

    That matters because `99 topics/` is section-owned. The file at the old path
    still holds every other writer's section and the reader's own prose, none of
    which migrates, while every existing wikilink keeps pointing at it.
    """

    def _entity(self, surfaces: dict[str, int]) -> Entity:
        key = canonical(next(iter(surfaces)))
        return Entity(
            key=key,
            surfaces=dict(surfaces),
            shows={"A"},
            episodes=[{"published_at": "2026-01-01T00:00:00Z", "title": "t", "podcast_name": "A"}]
            * sum(surfaces.values()),
        )

    def test_the_display_name_really_does_move(self) -> None:
        # The premise, pinned: if this ever stops being true the rest of this
        # class is guarding nothing.
        assert display_name({"Fortinet": 2}) == "Fortinet"
        assert display_name({"Fortinet": 2, "Fortinet Inc.": 2}) == "Fortinet Inc."
        # ...while canonical keeps both under one key, so it is only the name.
        assert canonical("Fortinet") == canonical("Fortinet Inc.")

    async def test_the_filename_survives_the_name_moving(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        settings = make_settings(tmp_path)
        early = self._entity({"Fortinet": 2})
        first = await write_entity_notes(store, settings, [early])
        assert first == ["entities/fortinet.md"]

        # The tie tips. Same entity, same key, longer spelling now wins.
        later = self._entity({"Fortinet": 2, "Fortinet Inc.": 2})
        assert display_name(later.surfaces) == "Fortinet Inc."
        second = await write_entity_notes(store, settings, [later])

        assert second == ["entities/fortinet.md"], "the note was renamed out from under its links"
        notes = sorted(p.name for p in (settings.output.digest_dir / "entities").glob("*.md"))
        assert notes == ["fortinet.md"], f"a second, orphaned note appeared: {notes}"

    async def test_the_heading_still_follows_the_better_spelling(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        # Only the filename is pinned. The note should still read correctly as
        # spellings settle, or pinning would freeze a bad early name on the page.
        settings = make_settings(tmp_path)
        await write_entity_notes(store, settings, [self._entity({"Fortinet": 2})])
        await write_entity_notes(
            store, settings, [self._entity({"Fortinet": 2, "Fortinet Inc.": 2})]
        )
        text = (settings.output.digest_dir / "entities/fortinet.md").read_text()
        assert "# Fortinet Inc." in text
        assert 'title: "Fortinet Inc."' in text

    async def test_a_name_is_pinned_once_and_reused(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        settings = make_settings(tmp_path)
        entity = self._entity({"Fortinet": 2})
        await write_entity_notes(store, settings, [entity])
        doc = await store.get(TOPIC_NAMES_DOC_ID)
        assert doc is not None
        assert doc["names"][entity.key] == "fortinet"

    async def test_a_name_another_run_pinned_first_is_not_overwritten(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        # Two processes naming the same entity must not disagree about the file.
        settings = make_settings(tmp_path)
        entity = self._entity({"Fortinet Inc.": 3})
        await store.put(
            {
                "_id": TOPIC_NAMES_DOC_ID,
                "type": "control",
                "key": "topic_names",
                "names": {entity.key: "fortinet"},
            }
        )
        written = await write_entity_notes(store, settings, [entity])
        assert written == ["entities/fortinet.md"]


class _FakeVaultListing:
    """Just enough of `LiveSyncVault` for `resolve_note_names`'s adoption
    check: a fixed answer to `entries_under`, no network involved."""

    def __init__(self, paths: list[str]) -> None:
        self._paths = paths

    async def entries_under(self, prefix: str) -> list[dict]:
        return [{"path": p} for p in self._paths if p.startswith(prefix.rstrip("/") + "/")]


class TestAnAliasAdoptsAnExistingPage:
    """Merging two keys in `canonical._ALIASES` must not re-split the page.

    A key with a brand-new alias target has no pin of its own yet — it is, from
    this app's own history, indistinguishable from a genuinely new topic. Left
    to `slugify(entity.name)` alone, it would propose its own guess and pin a
    *second* file the moment the merge takes effect, even though the entity
    already has a page (written under the pre-alias key, possibly by
    security-digest or clippings-topics, not this app at all). See `_adopt`.
    """

    def _entity(self, key: str, surfaces: dict[str, int]) -> Entity:
        return Entity(
            key=key,
            surfaces=dict(surfaces),
            shows={"A"},
            episodes=[{"published_at": "2026-01-01T00:00:00Z", "title": "t", "podcast_name": "A"}]
            * sum(surfaces.values()),
        )

    def test_the_most_common_surface_is_tried_first(self) -> None:
        entity = self._entity("shinyhunters", {"Shiny Hunters": 12})
        assert adopt_existing_filename(entity, {"shinyhunters", "fortinet"}) == "shinyhunters"

    def test_the_canonical_key_is_tried_if_no_surface_matches(self) -> None:
        # slugify("Shiny Hunters") == "shiny-hunters", which is not in
        # `existing` here — only the key's own slug, "shinyhunters", is.
        entity = self._entity("shinyhunters", {"Shiny Hunters": 12})
        assert adopt_existing_filename(entity, {"unrelated"}) is None
        assert adopt_existing_filename(entity, {"shinyhunters"}) == "shinyhunters"

    def test_nothing_existing_means_no_adoption(self) -> None:
        entity = self._entity("shinyhunters", {"Shiny Hunters": 12})
        assert adopt_existing_filename(entity, set()) is None

    async def test_resolve_note_names_adopts_over_proposing(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        # No prior pin for "shinyhunters" — as if `_ALIASES` just started
        # folding "Shiny Hunters" into it. Left alone this would propose
        # "shiny-hunters", pinning a second file beside the real one.
        entity = self._entity("shinyhunters", {"Shiny Hunters": 12})
        vault = _FakeVaultListing(["99 topics/shinyhunters.md", "99 topics/fortinet.md"])

        names = await resolve_note_names(
            store,
            [entity],
            vault=vault,
            entities_folder="99 topics",  # type: ignore[arg-type]
        )

        assert names[entity.key] == "shinyhunters"

    async def test_no_vault_falls_back_to_the_old_behaviour(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        entity = self._entity("shinyhunters", {"Shiny Hunters": 12})
        names = await resolve_note_names(store, [entity])
        assert names[entity.key] == "shiny-hunters"


class TestSeedingNamesFromNotesAlreadyInTheVault:
    """A note whose entity has dropped below the threshold is written by nobody,
    so nothing pins it. If it climbs back it would be named afresh, beside the
    old file — which still holds the other writers' sections."""

    async def test_existing_notes_keep_the_names_they_have(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        settings = make_settings(tmp_path)
        directory = settings.output.digest_dir / "entities"
        directory.mkdir(parents=True)
        (directory / "fortinet.md").write_text(
            '---\ntype: topic\ntitle: "Fortinet Inc."\n---\n\n# Fortinet Inc.\n',
            encoding="utf-8",
        )

        result = await seed_topic_note_names(store, settings.output.digest_dir)
        assert result == {"examined": 1, "pinned": 1}

        doc = await store.get(TOPIC_NAMES_DOC_ID)
        assert doc is not None
        # Keyed by what the note is *about*, not by its filename.
        assert doc["names"][canonical("Fortinet Inc.")] == "fortinet"

    async def test_it_is_safe_to_run_twice(self, tmp_path: Path, store: MemoryStore) -> None:
        settings = make_settings(tmp_path)
        directory = settings.output.digest_dir / "entities"
        directory.mkdir(parents=True)
        (directory / "azure.md").write_text(
            '---\ntitle: "Azure"\n---\n\n# Azure\n', encoding="utf-8"
        )
        await seed_topic_note_names(store, settings.output.digest_dir)
        again = await seed_topic_note_names(store, settings.output.digest_dir)
        assert again["pinned"] == 0

    async def test_no_entities_directory_is_not_an_error(
        self, tmp_path: Path, store: MemoryStore
    ) -> None:
        settings = make_settings(tmp_path)
        assert await seed_topic_note_names(store, settings.output.digest_dir) == {
            "examined": 0,
            "pinned": 0,
        }
