"""RETROSPECTIVE_DIAGNOSTIC. Initial stages for a fresh isolated directory."""
from common import *
def launch(command):
    log('command',sys.executable,'-B',*command)
    subprocess.run([sys.executable,'-B',*command],cwd=RUN,check=True)
if __name__=='__main__':
    require(not (RUN/'snapshots/01_sources.json').exists(),'use a new run directory')
    launch(['src/inventory.py'])
    launch(['src/events.py'])
    launch(['src/test_run.py','before'])
    launch(['src/freeze.py'])
