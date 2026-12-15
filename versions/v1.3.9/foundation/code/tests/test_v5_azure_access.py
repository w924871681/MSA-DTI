"""File-open regression tests for strict frozen Azure execution."""
import contextlib,io,json,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import inputs,run_targets

class AzureFileAccessTests(unittest.TestCase):
    def test_prefix_never_reads_tail(self):
        c=inputs.cases('azure')[0];seen=[];original=Path.read_bytes
        def read(p):
            seen.append(str(p))
            if str(p).endswith('_tail.bin'): raise AssertionError('future tail opened')
            return original(p)
        with mock.patch.object(Path,'read_bytes',read):
            self.assertEqual(inputs.digest(inputs.carrier('azure',c,None,prefix=True)),c['prefix_hash'])
        self.assertFalse(any(p.endswith('_tail.bin') for p in seen))

    def test_missing_manifest_strict_entry_rejects_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'outside'
            with mock.patch.object(inputs,'AZURE_SPLIT',Path(d)/'missing'),mock.patch.object(sys,'argv',[
                'run_targets','--dataset','azure','--tasks','1','--device','cpu',
                '--weights-dir','unused','--output-dir',str(out)]),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:run_targets.main()
            self.assertEqual(exc.exception.code,2);self.assertFalse(out.exists())

    def test_compatibility_missing_manifest_keeps_logical_slice(self):
        c=inputs.cases('azure')[0]
        with tempfile.TemporaryDirectory() as d,mock.patch.object(inputs,'AZURE_SPLIT',Path(d)):
            p=inputs.carrier('azure',c,None,prefix=True)
            self.assertEqual(inputs.digest(p),c['prefix_hash'])

    def test_future_tail_tamper_is_rejected_at_scoring(self):
        c=inputs.cases('azure')[0];original=Path.read_bytes
        def read(p):
            b=original(p)
            return (bytes([b[0]^1])+b[1:]) if str(p).endswith('_tail.bin') else b
        with mock.patch.object(Path,'read_bytes',read):
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                inputs.carrier('azure',c,None,prefix=False,allow_future=True)

if __name__=='__main__':unittest.main(verbosity=2)
