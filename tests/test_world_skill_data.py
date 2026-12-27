from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).parents[1] / 'ocean/osrs/tools'
sys.path.insert(0, str(TOOLS))
import gen_skill_data as skill


class SkillDataTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(skill.errors.clear)
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ('wiki_templates', 'wiki_item_ids', 'wiki_scenery_ids', 'wiki_npc_ids',
                     'cooking_variants', 'burnt_or', 'burnt', 'recipe_burnt_allow', 'cooking_lostcity',
                     'npcs', 'placements', 'spawns', 'anims', 'spotanims', 'exclude'):
            (self.d / f'{name}.tsv').touch()
        for name, keys in {
            'wiki_recipes': {"'perfect' ring", 'Conductor', 'Nettle tea', 'Black candle'},
            'recipe_tools': {'ring mould', 'conductor mould', 'tinderbox'},
            'recipe_ticks': {'Conductor', 'Nettle tea'},
            'recipe_facilities': {"'perfect' ring"},
        }.items():
            with (TOOLS / f'skill_data/{name}.tsv').open(encoding='utf-8') as src:
                (self.d / f'{name}.tsv').write_text(''.join(line for line in src if line.partition('\t')[0] in keys))
        (self.d / 'world.tsv').write_text('0\t0\t0\t0\n')
        (self.d / 'locs.tsv').write_text('16654\tahoy_grinder_loader\tLoader\t1\t1\t\t\t\t\t\t\n')
        (self.d / 'objs.tsv').write_text(''.join(f'{obj}\t{gameval}\t{name}\tN\t0\t0\t0\n' for obj, gameval, name in (
            (590, 'tinderbox', 'Tinderbox'), (995, 'coins', 'Coins'), (2347, 'hammer', 'Hammer'), (1633, 'crushed_gemstone', 'Crushed gem'),
            (1733, 'needle', 'Needle'), (29920, 'costumeneedle', 'Costume needle'), (1592, 'ring_mould', 'Ring mould'),
            (2365, 'perfect_gold_bar', "'perfect' gold bar"), (1603, 'ruby', 'Ruby'), (773, 'perfect_ruby_ring', "'perfect' ring"),
            (4200, 'fenk_lightning_mould', 'Conductor mould'), (2355, 'silver_bar', 'Silver bar'), (4201, 'fenk_conductor', 'Conductor'),
            (4237, 'bowl_nettlewater', 'Nettle-water'), (4239, 'bowl_nettletea', 'Nettle tea'))))
        self.cache = skill.Cache(str(self.d))
        self.wiki = skill.Wiki(str(self.d))
        self.facilities = {'fire': (1, ['Fire'], []), 'range': (2, ['Cooking range'], []),
                           'range_lumbridge': (4, [], []), 'range_hosidius': (8, [], []),
                           'furnace': (16, ['Furnace'], []), 'anvil': (32, ['Anvil'], [])}

    def generate(self):
        tables = skill.Tables(str(self.d))
        skill.processing(tables, self.wiki, self.cache, skill.Resolver(self.wiki, self.cache), str(self.d), self.facilities, {})
        return tables

    def test_tools_missing_ticks_and_facility_replacement(self):
        t = self.generate()
        self.assertEqual(skill.errors, [])
        self.assertCountEqual([(t.io[row['io_first'] + row['in_count']][0], row['facility'], row['ticks'], row['single'],
                                [t.groups[g] for g in t.reqs[row['req_first']:row['req_first'] + row['req_count']]])
                               for row in t.rows],
                              [(773, 16, 3, 4, [(1592,)]), (4201, 16, 3, 4, [(4200,)]),
                               (4239, 1, 4, 5, []), (4239, 2, 4, 5, [])])

    def test_conflicting_or_unused_recipe_inputs(self):
        for name, row, detail in (
            ('recipe_tools', 'ring mould\thammer', 'duplicate'),
            ('recipe_tools', 'ring mold\tring_mould', 'ring mold'),
            ('recipe_tools', 'needle\tneedle;', 'gameval'),
            ('recipe_ticks', 'Conductor\t4', 'duplicate'),
            ('recipe_ticks', "'perfect' ring\t5", 'missing wiki ticks'),
            ('recipe_facilities', "'perfect' ring\tAnvil", 'duplicate'),
            ('recipe_facilities', 'Conductr\tFurnace', 'Conductr'),
        ):
            with self.subTest(row=row):
                file = self.d / f'{name}.tsv'
                valid = file.read_text()
                file.write_text(valid + f'{row}\tsource\n')
                self.generate()
                self.assertRegex('\n'.join(skill.errors), f'{name}.tsv.*{detail}')
                file.write_text(valid)
                skill.errors.clear()

    def test_thieving_overrides_and_exclusions_are_scoped(self):
        (self.d / 'wiki_templates.tsv').write_text('Guard\t1\tThieving info\t1\t{"type":"Pickpocket"}\n')
        (self.d / 'coin_pouches.tsv').touch()
        (self.d / 'thieving_class.tsv').write_text('Guard\t-\t2\tsource\nGuard\t-\t3\tconflict\n')
        (self.d / 'chest_respawn.tsv').write_text('Stone chest\t0\tsource\n' * 2)
        (self.d / 'exclude.tsv').write_text('thieving\tGuard\tfirst\nthieving\tGuard\tsecond\nloot\tGuard\tother\n')
        wiki, t = skill.Wiki(str(self.d)), skill.Tables(str(self.d))
        skill.thieving(t, wiki, self.cache, skill.Resolver(wiki, self.cache), str(self.d), {})
        self.assertEqual(t.report, ['#\tthieving excluded\tGuard\tfirst'])
        self.assertCountEqual(skill.errors, ["exclude.tsv: duplicate key ('thieving', 'Guard')",
                                             "thieving_class.tsv: duplicate key 'Guard'", "chest_respawn.tsv: duplicate key 'Stone chest'"])

    def test_agility_overrides_use_course_and_step(self):
        (self.d / 'agility_courses.tsv').write_text('Course\tsource\nCourse\tsource\n')
        (self.d / 'wiki_agility_steps.tsv').write_text('Course\t1\t1\tNet\tNet\t10\t\nCourse\t1\t2\tNet\tNet\t20\t\n')
        (self.d / 'exclude.tsv').write_text('agility\tCourse#1\tfirst\nagility\tCourse#2\tsecond\n')
        (self.d / 'agility_step_versions.tsv').write_text('Course#1\tup\tsource\nCourse#2\tdown\tsource\n')
        (self.d / 'agility_moves.tsv').touch()
        (self.d / 'agility_marks.tsv').touch()
        (self.d / 'agility_lap_bonus.tsv').write_text('Course\t2\t20\tsource\nCourse\t2\t10\tconflict\n')
        t = skill.Tables(str(self.d))
        skill.agility(t, self.wiki, self.cache, str(self.d))
        self.assertEqual(t.report, ['#\tagility excluded\tCourse#1\tfirst', '#\tagility excluded\tCourse#2\tsecond'])
        self.assertCountEqual(skill.errors, ["agility_courses.tsv: duplicate key 'Course'",
                                             "agility_lap_bonus.tsv: duplicate key ('Course', '2')"])

    def test_conflicting_spell_overrides(self):
        (self.d / 'spell_dests.tsv').write_text('Lumbridge Teleport\t1\t2\t0\tsource\nLumbridge Teleport\t2\t3\t0\tconflict\n')
        (self.d / 'curse_spells.tsv').write_text('Bind\t8\t30\tsource\nBind\t9\t30\tconflict\n')
        (self.d / 'loc_spells.tsv').write_text('Charge Air Orb\tobelisk_air\tair_orb\tAir\tsource\n' * 2)
        skill.spells(skill.Tables(str(self.d)), self.wiki, self.cache, skill.Resolver(self.wiki, self.cache), str(self.d), {})
        self.assertCountEqual(skill.errors, ["spell_dests.tsv: duplicate key 'Lumbridge Teleport'",
                                             "curse_spells.tsv: duplicate key 'Bind'", "loc_spells.tsv: duplicate key 'Charge Air Orb'"])

    def test_bad_overrides_do_not_drop_or_retime_recipes(self):
        (self.d / 'recipe_ticks.tsv').write_text('Conductor\t3t\tsource\nNettle tea\t5\tsource\n')
        (self.d / 'recipe_facilities.tsv').write_text("'perfect' ring\tFurncae\tsource\n")
        self.generate()
        errors = '\n'.join(skill.errors)
        self.assertRegex(errors, 'recipe_ticks.tsv Conductor.*3t')
        self.assertRegex(errors, 'recipe_ticks.tsv Nettle tea.*5')
        self.assertRegex(errors, 'recipe_facilities.tsv.*perfect.*Furncae')

    def test_facilities_cannot_share_a_case_insensitive_alias(self):
        self.facilities['anvil'][1].append('FURNACE')
        self.generate()
        self.assertRegex('\n'.join(skill.errors), 'facilities.tsv.*FURNACE')

    def test_unknown_matcher_is_not_a_gameval(self):
        (self.d / 'facilities.tsv').write_text('bone_grinder\t\tgamevl:ahoy_grinder_loader\t-\tsource\n')
        skill.load_facilities(str(self.d), self.cache)
        self.assertRegex('\n'.join(skill.errors), 'facilities.tsv.*gamevl:ahoy_grinder_loader')


if __name__ == '__main__':
    unittest.main()
