"""Open the USB camera only while waypoint recognition is active."""
import threading
import time
import urllib.error
import urllib.request


class ManagedCamera:
    def __init__(self, camera, interval):
        self.camera_index = camera
        self.interval = interval
        self.stop_event = None
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.capture_thread = None
        self.send_thread = None

    def start(self):
        if self.capture_thread is not None:
            if self.capture_thread.is_alive():
                if self.stop_event.is_set():
                    raise RuntimeError('前回のカメラ切断が完了していません。')
                return
            self.capture_thread = None
        import cv2
        device = cv2.VideoCapture(self.camera_index)
        if not device.isOpened():
            device.release()
            raise RuntimeError(f'カメラ {self.camera_index} を開けません。')
        device.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.stop_event = threading.Event()
        stop_event = self.stop_event
        with self.condition:
            self.frame = None
            self.sequence = 0

        def capture():
            try:
                while not stop_event.is_set():
                    ok, frame = device.read()
                    if not ok:
                        print('カメラから画像を取得できません。', flush=True)
                        break
                    with self.condition:
                        self.frame = frame
                        self.sequence += 1
                        self.condition.notify_all()
            finally:
                device.release()
                stop_event.set()
                with self.condition:
                    self.condition.notify_all()

        self.capture_thread = threading.Thread(target=capture, daemon=True)
        self.send_thread = threading.Thread(target=self._send, args=(stop_event,), daemon=True)
        self.capture_thread.start()
        self.send_thread.start()
        print(f'カメラ {self.camera_index} に接続しました。', flush=True)

    def _send(self, stop_event):
        import cv2
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        last_sequence = 0
        next_send = time.monotonic()
        while not stop_event.is_set():
            if stop_event.wait(max(0, next_send - time.monotonic())):
                break
            with self.condition:
                self.condition.wait_for(
                    lambda: stop_event.is_set() or self.sequence > last_sequence,
                    timeout=5,
                )
                if stop_event.is_set():
                    break
                if self.sequence <= last_sequence:
                    continue
                frame = self.frame.copy()
                last_sequence = self.sequence
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok and not stop_event.is_set():
                request = urllib.request.Request(
                    'http://127.0.0.1:8765/infer', data=encoded.tobytes(),
                    headers={'Content-Type': 'image/jpeg'}, method='POST',
                )
                try:
                    with client.open(request, timeout=30) as response:
                        response.read()
                except (urllib.error.URLError, TimeoutError, OSError) as error:
                    if not stop_event.is_set():
                        print(f'画像送信失敗: {error}', flush=True)
            next_send = max(next_send + self.interval, time.monotonic())

    def stop(self):
        if self.capture_thread is None:
            return
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        self.capture_thread.join(timeout=2)
        if self.capture_thread.is_alive():
            raise RuntimeError('カメラの切断待ちがタイムアウトしました。')
        self.capture_thread = None
        self.send_thread = None
        print(f'カメラ {self.camera_index} を切断しました。', flush=True)
