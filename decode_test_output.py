from pathlib import Path

path = Path('test_out.txt')
if not path.exists():
    print('test_out.txt not found')
else:
    data = path.read_bytes()
    for encoding in ['utf-16le', 'utf-16', 'utf-8', 'latin1']:
        try:
            text = data.decode(encoding)
            print(f'--- decoded with {encoding} ---')
            print(text)
            break
        except Exception as e:
            print(f'failed {encoding}: {e}')
