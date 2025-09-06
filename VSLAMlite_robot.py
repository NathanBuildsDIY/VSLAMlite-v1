from skimage.metrics import structural_similarity as ssim
import cv2
import numpy as np
import matplotlib.pyplot as plt
from picamera2 import Picamera2
from gpiozero import PhaseEnableMotor
from time import sleep
import time
import os
import sys
from datetime import datetime
import imreg_dft as ird  # Add this with your imports!

#installation:
#sudo apt update && sudo apt upgrade -y
#sudo apt install -y \
#    python3-opencv \
#    python3-picamera2 \
#    python3-gpiozero \
#    python3-lgpio \
#    python3-numpy \
#    python3-matplotlib \
#    python3-scipy \
#    libatlas-base-dev \
#    libgl1-mesa-glx \
#    libglib2.0-dev
#pip3 install scikit-image imreg_dft

#Usage: python3 VSLAMlite_robot.py 300000 2 #this is 30 inches (300k) and 2 rows

class SimpleVisualSLAM:
    def __init__(self, distance_per_row, num_rows, scale_factor=1.0, max_features=500, min_matches=30):
        self.scale_factor = scale_factor
        self.max_features = max_features
        self.min_matches = min_matches

        self.orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8)

        self.positions = []
        self.distances = []
        self.times = []

        self.total_distance = 0
        self.row_distance = 0
        self.distance_per_row = distance_per_row
        self.num_rows = num_rows
        self.current_row = 1
        self.photo_counter = 0
        self.prev_row_last_photo = {}
        self.total_turn_angle = 0

        self.prev_frame = None
        self.prev_kp = None
        self.prev_des = None
        self.prev_position = None
        self.start_time = time.time()

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.save_dir = os.path.join("saved_frames", timestamp)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            
        self.left_dir_pin=5
        self.left_pwm_pin=6
        self.right_dir_pin=13
        self.right_pwm_pin=19
        # PhaseEnableMotor(pin_phase, pin_enable)
        self.left_motor = PhaseEnableMotor(phase=self.left_dir_pin, enable=self.left_pwm_pin)
        self.right_motor = PhaseEnableMotor(phase=self.right_dir_pin, enable=self.right_pwm_pin)
        self.alignment = "aligned"

    def track_features(self, curr_frame, frame_counter):
        gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        if self.prev_frame is None:
            kp, des = self.orb.detectAndCompute(gray, None)
            self.prev_frame = curr_frame
            self.prev_kp = kp
            self.prev_des = des
            self.prev_position = np.array([0.0, 0.0])
            self.positions.append(self.prev_position)
            return self.prev_position, curr_frame

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(self.prev_des, self.prev_des)
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) < self.min_matches:
            print(f"Insufficient matches: {len(matches)}")
            self.prev_frame = None
            self.prev_kp = None
            self.prev_des = None
            self.prev_position = None
            return None, curr_frame

        prev_pts = np.float32([self.prev_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        curr_pts = np.float32([self.prev_kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_frame, curr_frame, prev_pts, None, **lk_params)

        good_prev_pts = prev_pts[status == 1]
        good_curr_pts = new_pts[status == 1]

        displacement = np.sum(np.linalg.norm(good_curr_pts - good_prev_pts, axis=1))

        if displacement < 500:
            print("No significant movement detected.")
            self.distances.append(self.total_distance)
            self.times.append(time.time() - self.start_time)
            return None, curr_frame

        angle = np.radians(45) #Crud, this is left over from when the camera was at 45 degree position. Remove for next version.
        x_displacement = displacement * np.cos(angle)
        y_displacement = displacement * np.sin(angle)

        new_position = self.prev_position + np.array([x_displacement, y_displacement])
        self.positions.append(new_position)

        distance_travelled = np.linalg.norm(new_position - self.prev_position)

        self.total_distance += distance_travelled
        self.row_distance += distance_travelled
        self.distances.append(self.total_distance)
        self.times.append(time.time() - self.start_time)

        if int(self.row_distance) // 50000 > self.photo_counter or self.photo_counter == 0:
            self.photo_counter += 1
            filename = f"flipCompare_{self.current_row}_{self.photo_counter}.png"
            filepath = os.path.join(self.save_dir, filename)
            cv2.imwrite(filepath, curr_frame)
            print(f"Saved photo: {filename}")

            if self.current_row > 1:
                prev_row = self.current_row - 1
                best_alignment = None
                best_score = float('inf')
                best_prev_idx = None

                prev_row_last_photo = self.prev_row_last_photo.get(prev_row, 0)
                # Expected "matching" photo number in the previous row
                expected_prev = prev_row_last_photo - (self.photo_counter - 1)

                for offset in range(-1, 2):
                    prev_photo_number = expected_prev + offset
                    if prev_photo_number <= 0 or prev_photo_number > prev_row_last_photo:
                        continue

                    prev_filename = f"flipCompare_{prev_row}_{prev_photo_number}.png"
                    prev_filepath = os.path.join(self.save_dir, prev_filename)
                    if not os.path.exists(prev_filepath):
                        continue

                    alignment, score = self.flip_compare2(
                        filepath,
                        prev_filepath,
                        self.current_row,
                        self.photo_counter,
                        self.save_dir,
                        return_score=True
                    )

                    if score < best_score:
                        best_score = score
                        best_alignment = alignment
                        best_prev_idx = prev_photo_number

                if best_alignment:
                    print(f"[Best Match] Compared to {best_prev_idx}, alignment = {best_alignment}, score = {best_score:.3f}")


        self.prev_frame = curr_frame
        self.prev_kp = self.orb.detectAndCompute(curr_frame, None)[0]
        self.prev_des = self.orb.compute(curr_frame, self.prev_kp)[1]
        self.prev_position = new_position

        return new_position, curr_frame

    def flip_compare(self, img_path_current, img_path_previous, current_row, current_photonum, filepath, pixel_threshold=120, return_score=False):
        img1_gray = cv2.imread(img_path_previous, cv2.IMREAD_GRAYSCALE)
        img2_gray = cv2.imread(img_path_current, cv2.IMREAD_GRAYSCALE)
        img1_color = cv2.imread(img_path_previous)
        img2_color = cv2.imread(img_path_current)

        h1, w1 = img1_gray.shape
        h2, w2 = img2_gray.shape

        if current_row % 2 == 0:
            half1 = img1_gray[:, :w1 // 2]
            half2 = img2_gray[:, :w2 // 2]
            half1_color = img1_color[:, :w1 // 2]
            half2_color = img2_color[:, :w2 // 2]
        else:
            half1 = img1_gray[:, w1 // 2:]
            half2 = img2_gray[:, w2 // 2:]
            half1_color = img1_color[:, w1 // 2:]
            half2_color = img2_color[:, w2 // 2:]

        # Flip second image to simulate opposite direction
        rotated_half2 = cv2.flip(half2, -1)
        rotated_half2_color = cv2.flip(half2_color, -1)

        # Resize to match
        h = min(half1.shape[0], rotated_half2.shape[0])
        w = min(half1.shape[1], rotated_half2.shape[1])
        half1 = half1[:h, :w]
        rotated_half2 = rotated_half2[:h, :w]
        half1_color = half1_color[:h, :w]
        rotated_half2_color = rotated_half2_color[:h, :w]

        # ORB keypoints and matching
        orb = cv2.ORB_create(500)
        kp1, des1 = orb.detectAndCompute(half1, None)
        kp2, des2 = orb.detectAndCompute(rotated_half2, None)

        dx = 0  # default translation
        alignment = "aligned"
        ssim_score = 0

        if des1 is not None and des2 is not None and len(kp1) >= 10 and len(kp2) >= 10:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)

            if len(matches) >= 10:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

                H, _ = cv2.estimateAffinePartial2D(pts1, pts2)
                if H is not None:
                    dx = H[0, 2]  # Horizontal translation

                    if dx > pixel_threshold:
                        alignment = "right"
                    elif dx < -pixel_threshold:
                        alignment = "left"

        # Compute SSIM for confidence
        ssim_score, _ = ssim(half1, rotated_half2, full=True)

        # Draw keypoints
        half1_with_kp = cv2.drawKeypoints(half1_color, kp1 or [], None, color=(0, 255, 0))
        half2_with_kp = cv2.drawKeypoints(rotated_half2_color, kp2 or [], None, color=(0, 255, 0))
        combined_vis = np.hstack((half1_with_kp, half2_with_kp))

        # Annotate image
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        text_y = 30
        cv2.putText(combined_vis, f"Alignment: {alignment}", (10, text_y), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
        cv2.putText(combined_vis, f"dx: {dx:.2f}", (10, text_y + 50), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
        cv2.putText(combined_vis, f"SSIM: {ssim_score:.3f}", (10, text_y + 100), font, font_scale, (255, 0, 0), thickness, cv2.LINE_AA)

        # Save debug image
        os.makedirs(filepath, exist_ok=True)
        base_filename = f"flipCompare_vis_{current_row}_{current_photonum}_vs_{os.path.basename(img_path_previous).split('_')[-1].split('.')[0]}.png"
        out_path = os.path.join(filepath, base_filename)
        cv2.imwrite(out_path, combined_vis)

        if return_score:
            return alignment, 1.0 - ssim_score  # Higher SSIM → lower error
        else:
            return alignment

    def flip_compare2(self, img_path_current, img_path_previous, current_row, current_photonum, filepath, pixel_threshold=120, return_score=False):
        """
        Compare halves of previous and current images:
          - Use ECC to determine best match (alignment score)
          - Use PhaseCorr to determine left/right adjustment
        Inputs/outputs are same as original flip_compare.
        """

        img1_gray = cv2.imread(img_path_previous, cv2.IMREAD_GRAYSCALE)
        img2_gray = cv2.imread(img_path_current, cv2.IMREAD_GRAYSCALE)
        img1_color = cv2.imread(img_path_previous)
        img2_color = cv2.imread(img_path_current)

        h1, w1 = img1_gray.shape
        h2, w2 = img2_gray.shape

        # Select left or right half depending on row parity
        if current_row % 2 == 0:
            half1 = img1_gray[:, :w1 // 2]
            half2 = img2_gray[:, :w2 // 2]
            half1_color = img1_color[:, :w1 // 2]
            half2_color = img2_color[:, :w2 // 2]
        else:
            half1 = img1_gray[:, w1 // 2:]
            half2 = img2_gray[:, w2 // 2:]
            half1_color = img1_color[:, w1 // 2:]
            half2_color = img2_color[:, w2 // 2:]

        # Flip current half to simulate opposite direction
        rotated_half2 = cv2.flip(half2, -1)
        rotated_half2_color = cv2.flip(half2_color, -1)
    
        # Resize to match
        h = min(half1.shape[0], rotated_half2.shape[0])
        w = min(half1.shape[1], rotated_half2.shape[1])
        half1 = half1[:h, :w]
        rotated_half2 = rotated_half2[:h, :w]
        half1_color = half1_color[:h, :w]
        rotated_half2_color = rotated_half2_color[:h, :w]

        # Compute ECC alignment. Make sure images are float32 and normalized
        half1_f = cv2.normalize(half1.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
        rotated_half2_f = cv2.normalize(rotated_half2.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)

        warp_matrix = np.eye(2, 3, dtype=np.float32)
        warp_mode = cv2.MOTION_TRANSLATION
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)

        dx = 0  # default
        ecc_score = -1  # placeholder in case ECC fails or returns trivial

        try:
            ecc_tmp, warp_matrix = cv2.findTransformECC(
                half1_f, rotated_half2_f, warp_matrix,
                warp_mode, criteria
            )
            dx = warp_matrix[0, 2]

            # Ignore trivial / invalid ECC scores
            if 0.99 < ecc_tmp <= 1.0:  # 1.0 is usually trivial
                ecc_score = -1
            else:
                ecc_score = ecc_tmp

        except cv2.error:
            ecc_score = -1
            dx = 0

        # Compute fallback similarity using SSIM if ECC was ignored or invalid
        if ecc_score == -1:
            ssim_val, _ = ssim(half1, rotated_half2, full=True)
            # Normalize SSIM from [-1,1] (or 0-1 depending on your ssim impl) to 0-1
            ssim_norm = max(0.0, min(1.0, ssim_val))  # ensure within 0..1
            ecc_score = ssim_norm  # use normalized SSIM as similarity score

        # Determine move direction using PhaseCorr.
        shift, _ = cv2.phaseCorrelate(half1_f, rotated_half2_f)
        dx_phase_val = shift[0]
        
        if dx_phase_val > pixel_threshold:
            alignment = "left"
        elif dx_phase_val < -pixel_threshold:
            alignment = "right"
        else:
            alignment = "aligned"

        # Draw visualization
        half1_with_kp = cv2.cvtColor(half1_color, cv2.COLOR_BGR2RGB)
        half2_with_kp = cv2.cvtColor(rotated_half2_color, cv2.COLOR_BGR2RGB)
        combined_vis = np.hstack((half1_with_kp, half2_with_kp))

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        text_y = 30
        cv2.putText(combined_vis, f"Alignment: {alignment}", (10, text_y), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
        cv2.putText(combined_vis, f"dx_phase: {dx_phase_val:.2f}", (10, text_y + 50), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
        cv2.putText(combined_vis, f"ECC score: {ecc_score:.3f}", (10, text_y + 100), font, font_scale, (255, 0, 0), thickness, cv2.LINE_AA)

        # Save debug image
        os.makedirs(filepath, exist_ok=True)
        base_filename = f"flipCompare_vis_{current_row}_{current_photonum}_vs_{os.path.basename(img_path_previous).split('_')[-1].split('.')[0]}.png"
        out_path = os.path.join(filepath, base_filename)
        cv2.imwrite(out_path, combined_vis)

        if return_score:
            self.alignment = alignment
            return alignment, 1.0 - ecc_score  # higher ECC → lower error
        else:
            return alignment

    def turn_around(self, curr_frame, frame_index=0, angle_threshold=0.15):
        """
        Compare current frame with previous frame, compute angle difference using ORB + homography,
        save side-by-side image with angle annotation, and return angle.
        """
        if self.prev_frame is None:
            self.prev_frame = curr_frame
            return 0, curr_frame

        # Prepare grayscale frames with histogram equalization
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.equalizeHist(curr_gray)
        prev_gray = cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.equalizeHist(prev_gray)

        # Resize to match
        h = min(prev_gray.shape[0], curr_gray.shape[0])
        w = min(prev_gray.shape[1], curr_gray.shape[1])
        img1_gray = prev_gray[:h, :w]
        img2_gray = curr_gray[:h, :w]
        img1_color = self.prev_frame[:h, :w]
        img2_color = curr_frame[:h, :w]

        # ORB feature detection
        orb = cv2.ORB_create(500)
        kp1, des1 = orb.detectAndCompute(img1_gray, None)
        kp2, des2 = orb.detectAndCompute(img2_gray, None)

        angle = 0  # default
        if des1 is not None and des2 is not None and len(kp1) >= 10 and len(kp2) >= 10:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            if len(matches) >= 10:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
                H, _ = cv2.estimateAffinePartial2D(pts1.reshape(-1, 1, 2), pts2.reshape(-1, 1, 2))
                if H is not None:
                    rot_rad = np.arctan2(H[1, 0], H[0, 0])
                    angle = np.degrees(rot_rad)
                    if abs(angle) < angle_threshold or abs(angle) > 30:
                        angle = 0  # Ignore small/noisy or impossible angles

        # Combine and annotate
        combined_img = np.hstack((img1_color, img2_color))
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        text = f"Angle: {angle:.2f} degrees"
        cv2.putText(combined_img, text, (10, 40), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)

        # Save debug image
        base_filename = f"turn_compare_{frame_index:03d}.png"
        filepath = os.path.join(self.save_dir, base_filename)
        cv2.imwrite(filepath, combined_img)

        # Update for next frame
        self.prev_frame = curr_frame

        return angle, curr_frame

    def visualize_trajectory(self):
        x_vals = [pos[0] for pos in self.positions]
        y_vals = [pos[1] for pos in self.positions]

        plt.plot(x_vals, y_vals, label='Trajectory')
        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        plt.title(f'Camera Trajectory - Distance traveled: {self.total_distance:.2f} units')
        plt.legend()
        plt.show()

    def visualize_distance_vs_time(self):
        plt.plot(self.times, self.distances, label="Distance Traveled")
        plt.xlabel('Time (s)')
        plt.ylabel('Distance (units)')
        plt.title('Distance Traveled vs Time')
        plt.legend()
        plt.show()

    def stop(self):
        self.left_motor.stop()
        self.right_motor.stop()

    def move_forward(self, speed=0.5):
        self.left_motor.forward(speed)
        self.right_motor.forward(speed)

    def move_backward(self, speed=0.5):
        self.left_motor.backward(speed)
        self.right_motor.backward(speed)

    def turn_left(self, speed=0.5):
        self.left_motor.backward(speed)
        self.right_motor.forward(speed)

    def turn_right(self, speed=0.5):
        self.left_motor.forward(speed)
        self.right_motor.backward(speed)

    def jog_to_the(self):
        if self.alignment == "right":
            self.turn_right(1); time.sleep(0.6); self.stop(); time.sleep(1)
            self.move_forward(1); time.sleep(0.6); self.stop(); time.sleep(1)  
            self.turn_left(1); time.sleep(0.6); self.stop(); time.sleep(1)
            self.move_backward(1); time.sleep(0.6); self.stop(); time.sleep(1)  
        if self.alignment == "left":
            self.turn_left(1); time.sleep(0.6); self.stop(); time.sleep(1)
            self.move_forward(1); time.sleep(0.6); self.stop(); time.sleep(1)  
            self.turn_right(1); time.sleep(0.6); self.stop(); time.sleep(1)
            self.move_backward(1); time.sleep(0.6); self.stop(); time.sleep(1)  
        self.alignment = "aligned"
        
    def run(self):
        picam2 = Picamera2()
        camera_resolution = picam2.sensor_resolution
        config = picam2.create_still_configuration(main={"size": camera_resolution})
        picam2.configure(config)
        picam2.start()

        frame_counter = 0
        
        while self.current_row <= self.num_rows:
            time.sleep(1) #let things settle visually
            full_res_frame = picam2.capture_array()
            frame = cv2.resize(full_res_frame, (640, 480))

            if frame is None:
                print("Error: Failed to capture frame.")
                break

            new_position, frame_with_keypoints = self.track_features(frame, frame_counter)

            if new_position is not None:
                print(f"Row {self.current_row} | Current position: {new_position} | Row distance: {self.row_distance:.2f}")

            cv2.imshow('Frame with Keypoints', frame_with_keypoints)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
            # Realign if out of line
            if self.alignment in ("right", "left"):
                self.jog_to_the()

            frame_counter += 1
            self.move_forward(speed=1) #move forward
            time.sleep(0.3); self.stop();

            if self.row_distance >= self.distance_per_row:
                self.stop(); time.sleep(1) #stop at end of row, pause
                #end of row, reset things
                self.prev_row_last_photo[self.current_row] = self.photo_counter
                self.current_row += 1
                self.row_distance = 0
                self.photo_counter = 0  # reset photo counter for new row
            
                self.total_turn_angle = 0 # zero out to start a new turn
                print(f"End of row {self.current_row}, turning around...")
                turn_counter = 0
                move_to_new_row_flag = False
                while abs(self.total_turn_angle) < 150:
                    #150/75 works best, 90/180 turns too far. don't know why
                    time.sleep(1) #let visuals settle before snapping
                    full_res_frame = picam2.capture_array()
                    frame = cv2.resize(full_res_frame, (640, 480))
                    current_turn_angle, frame_with_keypoints = self.turn_around(frame, frame_index=turn_counter)
                    self.total_turn_angle = self.total_turn_angle + current_turn_angle
                    turn_counter = turn_counter + 1
                    print(f"Total Turn: {self.total_turn_angle}")
                    cv2.imshow('Frame with Keypoints', frame_with_keypoints)
                    if abs(self.total_turn_angle) > 75 and move_to_new_row_flag == False:
                        #drive forward at 90 degrees to move into next row
                        move_to_new_row_flag = True
                        self.move_forward(speed = 1) #back up to start new row - the turn puts the front end deep into row already
                        time.sleep(0.6)
                    if self.current_row %2 == 0: 
                        self.turn_left(speed=1) #start/continue turning
                    else:
                        self.turn_right(speed=1)
                    time.sleep(0.3); self.stop(); time.sleep(0.1) #halt for photo/processing
                self.stop() #stop turning
                self.move_backward(speed = 1) #back up to start new row - the turn puts the front end deep into row already
                time.sleep(2.3)
                self.stop() #stop backing

        picam2.stop()
        cv2.destroyAllWindows()

        self.visualize_distance_vs_time()

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 yourscript.py <distance_per_row> <num_rows>")
        sys.exit(1)

    distance_per_row = float(sys.argv[1])
    num_rows = int(sys.argv[2])

    slam_system = SimpleVisualSLAM(distance_per_row=distance_per_row, num_rows=num_rows)
    slam_system.run()
