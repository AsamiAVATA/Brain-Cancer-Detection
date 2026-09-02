import subprocess
import sys
from pathlib import Path

REQ = Path(r'C:/Users/asami AVATA/Desktop/Brain/requirements.txt')
print('Installing from', REQ)
try:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(REQ)])
    print('Install completed')
except subprocess.CalledProcessError as e:
    print('Install failed with return code', e.returncode)
    raise
