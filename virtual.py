import cv2
import mediapipe as mp
import pyautogui
import speech_recognition as sr
import threading
import math
import os
import time

# -------------------- HAND SETUP --------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

dragging = False
click_time = 0

action_delay = 0.5
last_action_time = 0


# -------------------- VOICE CONTROL --------------------
def voice_control():
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.pause_threshold = 0.8

    mic = sr.Microphone()

    while True:
        try:
            with mic as source:
                recognizer.adjust_for_ambient_noise(source, duration=1)
                print("Speak command...")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=4)

            command = recognizer.recognize_google(audio).lower()
            print("Voice:", command)

            if "left click" in command:
                pyautogui.click()

            elif "right click" in command:
                pyautogui.rightClick()

            elif "scroll up" in command:
                pyautogui.scroll(500)

            elif "scroll down" in command:
                pyautogui.scroll(-500)

            elif "open notepad" in command:
                os.system("notepad")

            elif "open chrome" in command:
                os.system("start chrome")

            elif "exit voice" in command:
                break

        except:
            pass


voice_thread = threading.Thread(target=voice_control)
voice_thread.daemon = True
voice_thread.start()


# -------------------- MAIN LOOP --------------------
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape

            # Landmarks
            x1 = int(hand.landmark[8].x * w)   # Index
            y1 = int(hand.landmark[8].y * h)

            x2 = int(hand.landmark[4].x * w)   # Thumb
            y2 = int(hand.landmark[4].y * h)

            x3 = int(hand.landmark[12].x * w)  # Middle
            y3 = int(hand.landmark[12].y * h)

            # Move Cursor
            screen_x = screen_w / w * x1
            screen_y = screen_h / h * y1
            pyautogui.moveTo(screen_x, screen_y)

            # Distances
            thumb_index = math.hypot(x2 - x1, y2 - y1)
            index_middle = math.hypot(x3 - x1, y3 - y1)

            current_time = time.time()

            if current_time - last_action_time > action_delay:

                # -------- DRAG --------
                if thumb_index < 25 and index_middle > 50:
                    if not dragging:
                        pyautogui.mouseDown()
                        dragging = True
                    cv2.putText(frame, "DRAG", (50,50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                    last_action_time = current_time

                elif dragging and thumb_index > 50:
                    pyautogui.mouseUp()
                    dragging = False
                    last_action_time = current_time

                # -------- RIGHT CLICK --------
                elif index_middle < 25:
                    pyautogui.rightClick()
                    cv2.putText(frame, "RIGHT CLICK", (50,100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
                    last_action_time = current_time

                # -------- DOUBLE CLICK --------
                elif thumb_index < 25 and (current_time - click_time < 0.4):
                    pyautogui.doubleClick()
                    cv2.putText(frame, "DOUBLE CLICK", (50,150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,255), 2)
                    click_time = 0
                    last_action_time = current_time

                # -------- LEFT CLICK --------
                elif thumb_index < 25:
                    pyautogui.click()
                    cv2.putText(frame, "LEFT CLICK", (50,200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                    click_time = current_time
                    last_action_time = current_time

                # -------- SCROLL --------
                elif index_middle < 40:
                    if y1 < h//2:
                        pyautogui.scroll(300)
                        cv2.putText(frame, "SCROLL UP", (50,250),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
                    else:
                        pyautogui.scroll(-300)
                        cv2.putText(frame, "SCROLL DOWN", (50,250),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
                    last_action_time = current_time

            # -------- CLOSE WINDOW (3 FINGERS) --------
            fingers = []

            # Thumb
            if hand.landmark[4].x < hand.landmark[3].x:
                fingers.append(1)
            else:
                fingers.append(0)

            # Other fingers
            for tip in [8, 12, 16, 20]:
                if hand.landmark[tip].y < hand.landmark[tip - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            if fingers == [0, 1, 1, 1, 0]:
                cv2.putText(frame, "CLOSE WINDOW", (50,300),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                pyautogui.hotkey("alt", "f4")
                time.sleep(1)

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()