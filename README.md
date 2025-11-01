import mediapipe as mp

import cv2

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mphands = mp.solutions.hands
cap = cv2.VideoCapture(0)
hands = mphands.Hands()
while True:
    data, image =cap.read()
    image = cv2.cvtColor(cv2.flip(image,1),cv2.COLOR_BGR2RGB)
    
    results = hands.process(image)
    
    image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
    
    if results.multi_hand_landmarks:

        for hand_landmark in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmark,mphands.HAND_CONNECTIONS     )
    cv2.imshow('handtracker', image)
    cv2.waitKey(1)


