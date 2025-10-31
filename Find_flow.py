import cv2
import numpy as np
import time


def draw_flow_arrows(frame, flow, step=16, mag_threshold=1.5, mask=None, color=(0, 255, 0)):
    """
    Draw vector arrows representing optical flow on the frame.

    - frame: BGR image to draw on
    - flow: HxWx2 optical flow (u,v)
    - step: grid step size for sampling flow vectors
    - mag_threshold: minimum magnitude to draw an arrow
    - mask: optional binary mask (same HxW), draw only where mask>0
    - color: arrow color in BGR
    """
    h, w = frame.shape[:2]
    y_coords, x_coords = np.mgrid[step // 2:h:step, step // 2:w:step].astype(int)

    fx = flow[y_coords, x_coords, 0]
    fy = flow[y_coords, x_coords, 1]

    mag = np.sqrt(fx ** 2 + fy ** 2)

    # If a mask is provided, apply it to sampling points (nearest pixel)
    if mask is not None:
        valid = mask[y_coords, x_coords] > 0
    else:
        valid = np.ones_like(mag, dtype=bool)

    # Apply magnitude threshold
    valid &= (mag >= mag_threshold)

    for (x, y, u, v, ok) in zip(x_coords.ravel(), y_coords.ravel(), fx.ravel(), fy.ravel(), valid.ravel()):
        if not ok:
            continue
        end_point = (int(x + u), int(y + v))
        cv2.arrowedLine(frame, (int(x), int(y)), end_point, color, 1, tipLength=0.3)


def flow_to_color(flow):
    """
    Convert dense optical flow to a color image using the HSV mapping:
    - Hue encodes direction (angle)
    - Value encodes magnitude (normalized)
    """
    h, w = flow.shape[:2]
    fx, fy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=True)

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    # OpenCV Hue [0,179], angle is [0,360)
    hsv[..., 0] = (ang / 2).astype(np.uint8)
    hsv[..., 1] = 255
    # Normalize magnitude to [0,255]
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr, mag


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera. Try a different index or check permissions.")
        return

    # Background subtractor to emphasize human/moving regions (general movement)
    backsub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

    # Read first frame
    ok, prev_frame = cap.read()
    if not ok:
        print("Error: Failed to read from camera.")
        return

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    fps_t0 = time.time()
    frame_count = 0

    print("Controls: q = quit, p = pause/resume")
    paused = False

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Warning: Failed to grab frame. Exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Dense optical flow (Farneback)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )

            # Flow color map
            flow_color, mag = flow_to_color(flow)

            # Motion mask (focus on general human movement)
            fgmask = backsub.apply(frame)
            # Clean mask a bit
            fgmask = cv2.medianBlur(fgmask, 5)
            fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)[1]

            # Prepare display frames
            arrows_frame = frame.copy()  # arrows overlay
            raw_frame = frame.copy()     # raw camera view

            # Auto-tune magnitude threshold relative to current motion
            # Use a robust statistic to adapt: median + a margin
            med_mag = float(np.median(mag))
            thr = max(1.0, med_mag * 1.5)

            draw_flow_arrows(arrows_frame, flow, step=16, mag_threshold=thr, mask=fgmask, color=(0, 255, 0))

            # FPS calculation
            frame_count += 1
            if frame_count >= 10:
                dt = time.time() - fps_t0
                fps = frame_count / dt if dt > 0 else 0.0
                fps_text = f"FPS: {fps:.1f}"
                fps_t0 = time.time()
                frame_count = 0
            else:
                fps_text = None

            if fps_text:
                cv2.putText(raw_frame, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(arrows_frame, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(flow_color, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Labels per panel
            cv2.putText(raw_frame, "Camera Feed", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(arrows_frame, "Optical Flow Arrows (masked to motion)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(flow_color, "Optical Flow Color Map (HSV)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Compose a single window: raw | arrows | color map
            combined = cv2.hconcat([raw_frame, arrows_frame, flow_color])

            # Optional auto-scaling to keep the window manageable
            max_display_width = 1600
            if combined.shape[1] > max_display_width:
                scale = max_display_width / combined.shape[1]
                combined = cv2.resize(combined, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            cv2.imshow("Optical Flow (Raw | Arrows | Color)", combined)

            prev_gray = gray

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
