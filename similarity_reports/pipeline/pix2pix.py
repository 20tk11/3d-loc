import subprocess
import sys
import tarfile
from pathlib import Path

def transform(source, destination, checkpoint, config):
    archive_dir = destination.parent / 'archive'
    command = [sys.executable, str(Path(__file__).with_name('pix2pix_original.py')),
               '--input', str(source), '--checkpoint', str(checkpoint), '--output', str(archive_dir),
               '--img-size', str(config['img_size']), '--loader-workers', '0']
    if not config['amp']:
        command.append('--no-amp')
    if not config['crop_input']:
        command.append('--no-crop-input')
    subprocess.run(command, check=True)
    archive = archive_dir / (source.parent.name + '.tar')
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        if len(members) != 1 or members[0].name != source.stem + '.png' or not members[0].isfile():
            raise RuntimeError('Unexpected Pix2Pix archive contents')
        destination.write_bytes(tar.extractfile(members[0]).read())
    return {'file': str(destination), 'checkpoint': str(checkpoint), 'command': command}
