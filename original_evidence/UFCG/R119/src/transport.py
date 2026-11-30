from pathlib import Path
root=Path(__file__).resolve().parents[1]
old=next(root.parent.glob("20261120_R55_*"))/"src/transport.py"
setup,marker,dispatch=old.read_text(encoding="utf8").partition("for line in sys.stdin:")
assert marker
env={"__file__":str(old),"__name__":"__main__"}
exec(compile(setup,str(old),"exec"),env)
env.update(LOCAL=root,REMOTE="/dev/shm/msa_dti_paper1_r18_20261116/r119_external_confirm_20261123")
exec(compile(marker+dispatch,str(old),"exec"),env)
