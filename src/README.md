# 코드

| 파일 | 두는 곳 | 하는 일 |
| --- | --- | --- |
| `make_map3.py` | 아무 폴더 | 실행하면 `~/marker_ws`에 ROS 2 패키지 `marker_drive`를 만들고 빌드합니다. 네 개 노드의 소스가 이 파일 안에 들어 있습니다 |
| `lane.py` | `~/face_cam/` | 차선 인식, 모터 포트와 방향, 기본 속도, 노란색 범위. `make_map3.py`가 가져다 씁니다 |

`make_map3.py`는 실행할 때 `lane.py`의 커브 주행 부분을 한 줄 고칩니다. 원본은 `~/face_cam/lane_before_course.py`로 백업됩니다.

비밀번호와 API 키가 든 파일은 올리지 않습니다.
