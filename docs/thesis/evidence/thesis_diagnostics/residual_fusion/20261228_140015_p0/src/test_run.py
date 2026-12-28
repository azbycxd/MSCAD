from common import *
import re
phase=sys.argv[1]
assert phase in ('before','after')
cmd=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--basetemp',str(RUN/'tmp'/phase),'tests']
env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONDONTWRITEBYTECODE='1')
r=subprocess.run(cmd,cwd=RUN,env=env,capture_output=True,text=True,encoding='utf8')
out=r.stdout+r.stderr
log(phase,cmd,out)
dump('snapshots/tests_'+phase+'.json',dict(utc=now(),command=cmd,output=out,exit_code=r.returncode,passed=int(re.search(r'(\d+) passed',out).group(1)) if ' passed' in out else 0))
sys.exit(r.returncode)
