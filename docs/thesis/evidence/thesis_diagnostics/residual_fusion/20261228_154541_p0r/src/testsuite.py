"""P0-R targeted tests. Do not invoke the historical test launcher."""
from base_r import *
def tests(phase):
    cmd=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--basetemp',str(D/'tmp'/phase),str(P/'tests'),str(D/'tests')]
    env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONPATH=str(D/'src')+os.pathsep+str(P/'src')+os.pathsep+str(V/'_deps'))
    p=subprocess.run(cmd,cwd=D,env=env,capture_output=True,text=True,encoding='utf8')
    import re
    out=p.stdout+p.stderr
    log(phase,out)
    require(p.returncode==0,phase)
    save('snapshots/tests_'+phase+'.json',status='COMPLETED',passed=int(re.search(r'(\d+) passed',out).group(1)),command=cmd,output=out)
if __name__=='__main__':tests(sys.argv[1])