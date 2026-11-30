"""Regression: sealed A-stage reference, not stale static protocol, controls screening."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

source=Path(__file__).resolve().parents[1]/'screening.py'
spec=importlib.util.spec_from_file_location('screening',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'outputs').mkdir()
        self.path=self.root/'outputs/stage_a_reference.json'
        self.doc={'architecture_index':55,'source_checkpoints':{'H1':{'sha256':'h1'},'H4':{'sha256':'h4'}}}
        self.path.write_text(json.dumps(self.doc),encoding='utf8')
        self.run={'signature':{'a_reference_sha256':m.sha(self.path)}}
        self.profiles={(55,1):(10,20,'h1'),(55,4):(30,40,'h4')}

    def test_sealed_a55_selected_despite_legacy_a22(self):
        (self.root/'protocol.json').write_text('{"screening_reference":{"arch_id":22}}')
        self.assertEqual(m.resolve_reference(self.root,self.run,self.profiles),55)

    def test_modified_seal_is_rejected(self):
        self.doc['architecture_index']=22;self.path.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError,'Changed A reference'):m.resolve_reference(self.root,self.run,self.profiles)

    def test_mismatched_source_hash_is_rejected(self):
        self.profiles[(55,4)]=(30,40,'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint differs'):m.resolve_reference(self.root,self.run,self.profiles)

    def test_missing_reference_has_no_static_fallback(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):m.resolve_reference(self.root,self.run,self.profiles)

if __name__=='__main__':unittest.main()
