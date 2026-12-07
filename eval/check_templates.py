"""Check every Cypher template against an independent pandas computation.

For each case the router (retrieval/router.py) builds the template calls from resolved slots, the calls
run on the Milestone 2 graph in Neo4j, and the same parameters go to the pandas version in
eval/template_reference.py. Every column the two share is compared (numbers to 0.01 for rounded
columns). Also checks that no template writes to the graph and that the graph still has the Milestone 2
counts afterwards.

Run from the project root (Neo4j must be running):  python -m eval.check_templates
Writes eval/results/template_checks.json; the last line is TEMPLATE_CHECKS_PASSED or ..._FAILED.
"""

import json
import math
import os
import sys
import time

from nlu.entities import Season, Slots
from retrieval.graph import Graph, to_plain
from retrieval.router import plan, pre_race_calls
from retrieval.templates import TEMPLATES
from eval.template_reference import Reference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "eval", "results", "template_checks.json")

HAM, VER, NOR, RIC, LEC, BOT, MSC, SEN, PRO, FAN = 1, 830, 846, 817, 844, 822, 30, 102, 117, 579
MCL, WIL, FER, RBR, MER = 1, 3, 6, 9, 131
SILVERSTONE, MONZA, MONACO, LOSAIL, INTERLAGOS = 9, 14, 6, 78, 18
R_GER19, R_ITA21, R_QAT23, R_ABU21, R_ITA88, R_INDY50, R_BRA08, R_ABU24, R_SMR94 = 1020, 1065, 1115, 1073, 383, 835, 35, 1144, 259


def season(a, b=None, kind=None, years=None):
    b = a if b is None else b
    return Season(a, b, kind or ("single" if a == b else "range"), "", years or [])


def before(year):
    return Season(1950, year - 1, "before", "", [])


CASES = [
    # (case id, intent, slots, question text)
    ("brief_hamilton_silverstone", "driver_performance", Slots(driver=HAM, circuit=SILVERSTONE, season=before(2020)), ""),
    ("leclerc_2022", "driver_performance", Slots(driver=LEC, season=season(2022)), ""),
    ("verstappen_career", "driver_performance", Slots(driver=VER), ""),
    ("fangio_1950s_with_indy_years", "driver_performance", Slots(driver=FAN, season=season(1950, 1959)), ""),
    ("hamilton_in_uk_country", "driver_performance", Slots(driver=HAM, country="UK"), ""),
    ("hamilton_brazil_gp_name_renames", "driver_performance", Slots(driver=HAM, race_name="Brazilian Grand Prix"), ""),
    ("norris_abu_dhabi_2024", "driver_performance", Slots(driver=NOR, race=R_ABU24), ""),
    ("norris_before_debut_empty", "driver_performance", Slots(driver=NOR, season=season(2010)), ""),
    ("mclaren_2024", "constructor_season_stats", Slots(constructor=MCL, season=season(2024)), ""),
    ("ranking_1988", "constructor_season_stats", Slots(season=season(1988)), ""),
    ("ranking_2021_top3", "constructor_season_stats", Slots(season=season(2021), top_n=3), ""),
    ("brief_williams_reliability", "constructor_reliability", Slots(constructor=WIL, season=season(2014, 2021)), ""),
    ("reliability_ranking_2014_2021", "constructor_reliability", Slots(season=season(2014, 2021)), ""),
    ("reliability_ranking_2023", "constructor_reliability", Slots(season=season(2023)), ""),
    ("brief_norris_ricciardo_mclaren", "head_to_head", Slots(driver=NOR, driver2=RIC, constructor=MCL), ""),
    ("hamilton_bottas_m2_q3", "head_to_head", Slots(driver=HAM, driver2=BOT), ""),
    ("senna_prost_all", "head_to_head", Slots(driver=SEN, driver2=PRO), ""),
    ("brief_german_gp_2019", "race_result", Slots(race=R_GER19), ""),
    ("indy_500_1950_top5", "race_result", Slots(race=R_INDY50, top_n=5), ""),
    ("hamilton_brazil_2008", "race_result", Slots(race=R_BRA08, driver=HAM), ""),
    ("monza_info", "circuit_facts", Slots(circuit=MONZA), ""),
    ("monaco_since_2000", "circuit_facts", Slots(circuit=MONACO, season=season(2000, 2024)), ""),
    ("circuits_usa", "circuit_facts", Slots(country="USA"), ""),
    ("circuits_italy", "circuit_facts", Slots(country="Italy"), ""),
    ("brief_monza_2021_grid", "qualifying_grid", Slots(race=R_ITA21), ""),
    ("san_marino_1994_grid", "qualifying_grid", Slots(race=R_SMR94), ""),
    ("monza_1988_grid_no_quali_data", "qualifying_grid", Slots(race=R_ITA88), ""),
    ("pole_abu_dhabi_2024", "qualifying_grid", Slots(race=R_ABU24, grid_position=1), ""),
    ("leclerc_quali_2022", "qualifying_grid", Slots(driver=LEC, season=season(2022)), ""),
    ("senna_quali_career", "qualifying_grid", Slots(driver=SEN), ""),
    ("poles_2023", "qualifying_grid", Slots(season=season(2023)), ""),
    ("brief_qatar_2023_pits", "pit_stops", Slots(race=R_QAT23), ""),
    ("abu_dhabi_2021_hamilton_pits", "pit_stops", Slots(race=R_ABU21, driver=HAM), ""),
    ("pits_2023", "pit_stops", Slots(season=season(2023)), ""),
    ("pits_red_bull_2022", "pit_stops", Slots(season=season(2022), constructor=RBR), ""),
    ("pits_2005_empty", "pit_stops", Slots(season=season(2005)), ""),
    ("season_2021", "season_history", Slots(season=season(2021)), "who led the championship in 2021"),
    ("seasons_list_1950_2024", "season_history", Slots(season=season(1950, 2024, "list", [1950, 2024])), "races"),
    ("brief_team_changes_2020_2021", "season_history", Slots(season=season(2020, 2021)),
     "which drivers changed teams between 2020 and 2021"),
    ("team_changes_into_2024", "season_history", Slots(season=season(2024)), "who switched teams in 2024"),
]

# Pre-race facts for the podium explanation: (case id, driver, constructor, circuit, season, race date)
PRE_RACE_CASES = [
    ("pre_norris_abu_dhabi_2024", NOR, MCL, 24, 2024, "2024-12-08"),
    ("pre_verstappen_silverstone_2024", VER, RBR, SILVERSTONE, 2024, "2024-07-07"),
    ("pre_first_race_of_2024_empty_season", VER, RBR, 3, 2024, "2024-03-02"),
    ("pre_hamilton_monza_2008", HAM, MCL, MONZA, 2008, "2008-09-14"),
]


def _norm(v):
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    return v


def _same(a, b, key):
    a, b = _norm(a), _norm(b)
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) or isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 0.0051 + 1e-9 * abs(float(b))
    return str(a) == str(b)


def compare(neo_rows, ref_rows):
    if len(neo_rows) != len(ref_rows):
        return False, f"row count: neo4j {len(neo_rows)}, pandas {len(ref_rows)}"
    for i, (n, r) in enumerate(zip(neo_rows, ref_rows)):
        for key in set(n) & set(r):
            if not _same(n[key], r[key], key):
                return False, f"row {i} column {key}: neo4j {n[key]!r}, pandas {_norm(r[key])!r}"
    return True, ""


def graph_counts(graph):
    _c, rec = graph.query("MATCH (n) RETURN count(n) AS n", {})
    nodes = rec[0]["n"]
    _c, rec = graph.query("MATCH ()-[r]->() RETURN count(r) AS n", {})
    return nodes, rec[0]["n"]


def main():
    ref = Reference()
    graph = Graph.from_config()
    used, report, failures = set(), [], 0
    try:
        before_counts = graph_counts(graph)
        jobs = [(cid, intent, call) for cid, intent, slots, text in CASES for call in plan(intent, slots, text)]
        jobs += [(cid, "podium_prediction", call) for cid, *args in PRE_RACE_CASES for call in pre_race_calls(*args)]
        for case_id, intent, call in jobs:
            used.add(call.name)
            t0 = time.perf_counter()
            result = graph.run_call(call, intent)
            ms = (time.perf_counter() - t0) * 1000
            expected = getattr(ref, call.name)(call.params)
            ok, why = compare(result.rows, expected)
            failures += not ok
            shown = {k: v for k, v in call.params.items() if k not in ("mechanical", "lineage_a", "lineage_b")}
            print(f"{'ok  ' if ok else 'FAIL'} {case_id:<34} {call.name:<22} rows={len(result.rows):<3} "
                  f"{ms:6.0f} ms  {why}")
            report.append({"case": case_id, "intent": intent, "template": call.name, "params": shown,
                           "ok": ok, "problem": why, "rows": len(result.rows), "ms": round(ms, 1),
                           "first_rows": result.rows[:3],
                           "subgraph_statements": (result.subgraph or {}).get("statements")})
        after_counts = graph_counts(graph)
    finally:
        graph.close()

    unused = sorted(set(TEMPLATES) - used)
    unchanged = before_counts == after_counts == (51113, 163510)
    print(f"\ntemplates covered: {len(used)}/{len(TEMPLATES)}" + (f"  (not covered: {unused})" if unused else ""))
    print(f"graph unchanged by the templates: {unchanged} (nodes, relationships = {after_counts})")
    passed = failures == 0 and not unused and unchanged
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump({"passed": passed, "failures": failures, "checks": report}, handle, indent=1, default=str)
    print(f"{failures} mismatches in {len(report)} template runs")
    print("TEMPLATE_CHECKS_PASSED" if passed else "TEMPLATE_CHECKS_FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
