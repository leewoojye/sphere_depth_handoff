# 구체 영상 전용 실행 파일입니다. 이 파일 옆의 inputs/와 results/에서 입력을 읽습니다.
# 원본의 movie()로 3패널 영상을 계산한 뒤, 가운데 깊이 패널과 컬러바를 별도 MP4로 추출합니다.
# 결과는 outputs/에 저장합니다. 두 번째 실행부터는 --output으로 새 폴더를 지정할 수 있습니다.
from pathlib import Path
import argparse
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='100-mm 구체 깊이 영상 재현')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs', help='결과를 저장할 폴더')
    output = parser.parse_args().output.resolve()
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        parser.exit(1, 'libx264를 지원하는 ffmpeg를 설치하고 다시 실행하세요.\n')
    movie_name = 'sphere_box_and_roi_3panel_h264.mp4'
    middle_name = 'sphere_middle_depth_h264.mp4'
    for name in (movie_name, middle_name, 'sphere_3panel_samples.png'):
        if (output / name).exists():
            parser.exit(1, f'{name} 파일이 이미 있습니다. --output으로 새 결과 폴더를 지정하세요.\n')
    sys.path.insert(0, str(ROOT / 'results/261202_meeting_visuals'))
    import make_visuals
    output.mkdir(parents=True, exist_ok=True)
    make_visuals.OUT = output
    make_visuals.movie()
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-n', '-i', str(output / movie_name),
                    '-vf', 'crop=960:620:960:0', '-an', '-c:v', 'libx264', '-crf', '20',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output / middle_name)], check=True)
    print(f'가운데 패널 영상: {output / middle_name}')


if __name__ == '__main__':
    main()
