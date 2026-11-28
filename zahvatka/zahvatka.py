import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import time
import ssl
import certifi
import random

ssl._create_default_https_context = ssl._create_unverified_context

mp_pose = mp.solutions.pose
mp_selfie_segmentation = mp.solutions.selfie_segmentation
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

ASCII_CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"


class FallingChar:

    def __init__(self, x, y, char, color):
        self.x = x
        self.y = y
        self.char = char
        self.color = color
        self.velocity = 0
        self.gravity = 0.5
        self.lifetime = 300  # frames
        self.age = 0

    def update(self):
        self.velocity += self.gravity
        self.y += self.velocity
        self.age += 1

    def is_alive(self, max_height):
        return self.y < max_height and self.age < self.lifetime


def brightness_to_ascii(brightness):
    """Конвертирует яркость в ASCII символ"""
    index = int((brightness / 255) * (len(ASCII_CHARS) - 1))
    return ASCII_CHARS[index]


def calculate_distance(point1, point2):
    """Вычисляет расстояние между двумя точками"""
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


class BodyDetector:
    def __init__(self):
        self.segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=0)
        self.pose = mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=0
        )
        self.hands = mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=2
        )
        self.history = deque(maxlen=3)

    def process(self, frame):
        """Обрабатывает кадр и возвращает улучшенную маску"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Сегментация
        seg_results = self.segmentation.process(rgb_frame)
        mask = seg_results.segmentation_mask

        # Детекция позы
        pose_results = self.pose.process(rgb_frame)

        # Детекция рук
        hand_results = self.hands.process(rgb_frame)

        # Улучшение маски (упрощено)
        mask = cv2.GaussianBlur(mask, (3, 3), 0)
        self.history.append(mask)

        # Усреднение для стабильности
        if len(self.history) > 1:
            mask = np.mean(self.history, axis=0)

        # Бинаризация (упрощено)
        _, binary_mask = cv2.threshold(
            (mask * 255).astype(np.uint8),
            127,
            255,
            cv2.THRESH_BINARY
        )

        # Морфологические операции (упрощено)
        kernel = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

        return binary_mask / 255.0, pose_results, hand_results

    def cleanup(self):
        """Освобождение ресурсов"""
        self.segmentation.close()
        self.pose.close()
        self.hands.close()


def create_sand_particles(frame, mask):
    """Создает эффект песка из точек (оптимизированная версия для M2)"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    masked_gray = (gray * mask).astype(np.uint8)

    # Увеличиваем контрастность
    masked_gray = cv2.equalizeHist(masked_gray)

    # Параметры (сильно уменьшены для производительности)
    particle_width = 60  # было 80
    aspect_ratio = frame.shape[0] / frame.shape[1]
    particle_height = int(particle_width * aspect_ratio * 0.5)

    small_frame = cv2.resize(masked_gray, (particle_width, particle_height))
    small_mask = cv2.resize(mask, (particle_width, particle_height))

    # Создание изображения
    cell_width, cell_height = 10, 15  # увеличены для меньшего кол-ва итераций
    img_width = particle_width * cell_width
    img_height = particle_height * cell_height
    sand_image = np.zeros((img_height, img_width, 3), dtype=np.uint8)

    # Оптимизированное рисование песчинок
    for i in range(0, particle_height, 2):  # шаг 2 для пропуска строк
        for j in range(0, particle_width, 2):  # шаг 2 для пропуска столбцов
            if small_mask[i, j] > 0.1:
                pixel_value = small_frame[i, j]

                # Минимум частиц для производительности
                num_particles = int((pixel_value / 255) * 3) + 1  # было 5

                x_base = j * cell_width
                y_base = i * cell_height

                # Рисуем меньше песчинок
                for _ in range(num_particles):
                    x = x_base + random.randint(0, cell_width - 1)
                    y = y_base + random.randint(0, cell_height - 1)

                    # Яркость песчинки
                    brightness = int(pixel_value + random.randint(-15, 15))
                    brightness = max(50, min(255, brightness))

                    # Меньший размер песчинки
                    particle_size = 1 if random.random() > 0.3 else 2

                    color = (int(brightness), int(brightness), int(brightness))
                    cv2.circle(sand_image, (int(x), int(y)), particle_size, color, -1)

    return sand_image


def create_ascii_art(frame, mask, mode='white'):
    """Создает ASCII-арт"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    masked_gray = (gray * mask).astype(np.uint8)

    # Увеличиваем контрастность
    masked_gray = cv2.equalizeHist(masked_gray)

    # Параметры ASCII
    ascii_width = 100
    aspect_ratio = frame.shape[0] / frame.shape[1]
    ascii_height = int(ascii_width * aspect_ratio * 0.5)

    small_frame = cv2.resize(masked_gray, (ascii_width, ascii_height))
    small_mask = cv2.resize(mask, (ascii_width, ascii_height))

    # Создание изображения
    char_width, char_height = 8, 12
    img_width = ascii_width * char_width
    img_height = ascii_height * char_height
    ascii_image = np.zeros((img_height, img_width, 3), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.35
    font_thickness = 1

    # Рисование ASCII
    for i in range(ascii_height):
        for j in range(ascii_width):
            if small_mask[i, j] > 0.1:
                pixel_value = small_frame[i, j]
                ascii_char = brightness_to_ascii(pixel_value)

                x = j * char_width
                y = i * char_height + char_height

                # Выбор цвета по режиму
                if mode == 'matrix':
                    intensity = int(pixel_value * 0.8)
                    color = (0, intensity, 0)
                else:  # white
                    intensity = int(pixel_value * 0.8 + 50)
                    color = (intensity, intensity, intensity)

                cv2.putText(ascii_image, ascii_char, (x, y),
                            font, font_scale, color, font_thickness)

    return ascii_image


def draw_falling_chars(image, falling_chars):
    """Рисует падающие символы"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2

    for char_obj in falling_chars:
        # Затухание цвета со временем
        alpha = 1.0 - (char_obj.age / char_obj.lifetime)
        color = tuple(int(c * alpha) for c in char_obj.color)

        cv2.putText(image, char_obj.char,
                    (int(char_obj.x), int(char_obj.y)),
                    font, font_scale, color, font_thickness)


def main():
    print("=" * 50)
    print("🎥 ASCII Camera")
    print("=" * 50)
    print("\n📋 CONTROLS:")
    print("  ESC - Exit")
    print("  TAB - Toggle UI (FPS + Skeleton)")
    print("  1 - White ASCII mode")
    print("  2 - Matrix ASCII mode")
    print("  3 - Drawing mode (pinch to draw falling chars)")
    print("  4 - Direct drawing (pinch to draw lines)")
    print("  5 - Sand particles mode")
    print("  6 - Clean camera mode (original video)")
    print("\n⏳ Starting camera...\n")

    # Открываем камеру 0
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ ERROR: Cannot open camera 0!")
        return

    print(f"✅ Camera 0 opened successfully")

    # Настройка камеры для максимальной производительности
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    detector = BodyDetector()

    # Настройки
    mode = 'white'
    frame_count = 0
    drawing_enabled = False
    direct_drawing_enabled = False
    falling_chars = []
    prev_index_pos = None
    prev_thumb_pos = None
    drawing_layer = None
    show_ui = True  # новая переменная для UI элементов

    # Параметры рисования
    pinch_threshold = 0.05
    prev_pinched = False
    draw_cooldown = 0

    # FPS counter
    fps_start_time = time.time()
    fps_counter = 0
    fps = 0

    window_name = 'ASCII Camera'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("🎬 Camera started!\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Warning: Cannot read frame")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Режим чистой камеры - без обработки
            if mode == 'clean':
                output_image = frame.copy()
                img_h, img_w = output_image.shape[:2]

                # Детекция только для рисования
                if drawing_enabled or direct_drawing_enabled:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    hand_results = detector.hands.process(rgb_frame)
                else:
                    hand_results = None
            else:
                # Детекция для других режимов
                mask, pose_results, hand_results = detector.process(frame)

                # Создание изображения в зависимости от режима
                if mode == 'sand':
                    output_image = create_sand_particles(frame, mask)
                else:
                    output_image = create_ascii_art(frame, mask, mode)

                img_h, img_w = output_image.shape[:2]

                # Скелет (проекция справа снизу) - только для не-clean режимов и если UI включен
                if show_ui and pose_results.pose_landmarks:
                    pose_img = np.zeros((200, 200, 3), dtype=np.uint8)
                    mp_drawing.draw_landmarks(
                        pose_img,
                        pose_results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
                    )
                    if img_h > 210 and img_w > 210:
                        output_image[img_h - 210:img_h - 10, img_w - 210:img_w - 10] = pose_img

            # Инициализируем слой рисования если нужно
            if drawing_layer is None or drawing_layer.shape[:2] != (img_h, img_w):
                drawing_layer = np.zeros((img_h, img_w, 3), dtype=np.uint8)

            # Обработка рисования
            if (drawing_enabled or direct_drawing_enabled) and hand_results and hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    # Получаем координаты указательного (8) и большого (4) пальцев
                    index_finger = hand_landmarks.landmark[8]
                    thumb = hand_landmarks.landmark[4]

                    # Конвертируем в координаты экрана
                    index_x = int(index_finger.x * img_w)
                    index_y = int(index_finger.y * img_h)
                    thumb_x = int(thumb.x * img_w)
                    thumb_y = int(thumb.y * img_h)

                    # Вычисляем расстояние между пальцами
                    distance = calculate_distance(
                        (index_finger.x, index_finger.y),
                        (thumb.x, thumb.y)
                    )

                    # Проверяем, сведены ли пальцы
                    is_pinched = distance < pinch_threshold

                    # Рисуем индикатор на руке
                    if direct_drawing_enabled:
                        cv2.circle(output_image, (index_x, index_y), 3, (255, 0, 255), -1)
                        cv2.circle(output_image, (thumb_x, thumb_y), 3, (255, 0, 255), -1)
                    elif is_pinched:
                        cv2.circle(output_image, (index_x, index_y), 3, (0, 255, 0), -1)
                    else:
                        cv2.circle(output_image, (index_x, index_y), 3, (100, 100, 255), 1)
                        cv2.circle(output_image, (thumb_x, thumb_y), 3, (100, 100, 255), 1)

                    # Рисование
                    if direct_drawing_enabled:
                        if is_pinched:
                            if mode == 'matrix':
                                color = (0, 255, 0)
                            elif mode == 'clean':
                                color = (0, 0, 255)  # Красный для чистого режима
                            else:
                                color = (255, 255, 255)

                            if prev_index_pos is not None:
                                cv2.line(drawing_layer, prev_index_pos, (index_x, index_y), color, 2)

                            prev_index_pos = (index_x, index_y)
                            prev_thumb_pos = (thumb_x, thumb_y)
                        else:
                            prev_index_pos = None
                            prev_thumb_pos = None

                    elif drawing_enabled and is_pinched and draw_cooldown == 0:
                        char = random.choice(ASCII_CHARS[len(ASCII_CHARS) // 2:])

                        if mode == 'matrix':
                            color = (0, 255, 0)
                        elif mode == 'clean':
                            color = (0, 0, 255)  # Красный для чистого режима
                        else:
                            color = (255, 255, 255)

                        falling_chars.append(FallingChar(index_x, index_y, char, color))
                        draw_cooldown = 3

                    prev_pinched = is_pinched
            else:
                prev_index_pos = None
                prev_thumb_pos = None

            # Уменьшаем кулдаун
            if draw_cooldown > 0:
                draw_cooldown -= 1

            # Обновляем и рисуем падающие символы
            falling_chars = [char for char in falling_chars if char.is_alive(img_h)]
            for char in falling_chars:
                char.update()

            draw_falling_chars(output_image, falling_chars)

            # Накладываем слой рисования поверх
            if drawing_layer is not None:
                mask_draw = drawing_layer > 0
                output_image[mask_draw] = drawing_layer[mask_draw]

            # FPS счетчик
            fps_counter += 1
            if time.time() - fps_start_time > 1:
                fps = fps_counter / (time.time() - fps_start_time)
                fps_counter = 0
                fps_start_time = time.time()

            # FPS - белый пиксельный, меньший размер (только если UI включен)
            if show_ui:
                cv2.putText(output_image, f"FPS: {fps:.1f}", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_4)

            cv2.imshow(window_name, output_image)

            # Обработка клавиш
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC key
                print("\n👋 Exiting...")
                break
            elif key == ord('3'):
                drawing_enabled = not drawing_enabled
                if drawing_enabled:
                    direct_drawing_enabled = False
                status = "ENABLED" if drawing_enabled else "DISABLED"
                print(f"✏️  Drawing mode (pinch): {status}")
            elif key == ord('4'):
                direct_drawing_enabled = not direct_drawing_enabled
                if direct_drawing_enabled:
                    drawing_enabled = False
                else:
                    if drawing_layer is not None:
                        drawing_layer = np.zeros_like(drawing_layer)
                status = "ENABLED" if direct_drawing_enabled else "DISABLED"
                print(f"✏️  Direct drawing mode (both fingers): {status}")
            elif key == ord('1'):
                mode = 'white'
                print("▶️ Mode: WHITE ASCII")
            elif key == ord('2'):
                mode = 'matrix'
                print("▶️ Mode: MATRIX ASCII")
            elif key == ord('5'):
                mode = 'sand'
                print("▶️ Mode: SAND PARTICLES")
            elif key == ord('6'):
                mode = 'clean'
                print("▶️ Mode: CLEAN CAMERA")
            elif key == ord('6'):
                mode = 'clean'
                print("▶️ Mode: CLEAN CAMERA")
            elif key == 9:  # TAB key
                show_ui = not show_ui
                status = "SHOWN" if show_ui else "HIDDEN"
                print(f"🎨 UI (FPS + Skeleton): {status}")

            frame_count += 1

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        print("\n🧹 Cleaning up...")
        detector.cleanup()
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Program terminated successfully")


if __name__ == "__main__":
    main()