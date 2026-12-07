import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAML_SENDIRI = os.path.join(BASE_DIR, "stereo_calibration_param", "stereo_calibration_sendiri.yaml")
YAML_YUKE = os.path.join(BASE_DIR, "stereo_calibration_param", "stereo_calibration_yuke.yaml")
DEFAULT_YAML = YAML_SENDIRI if os.path.exists(YAML_SENDIRI) else YAML_YUKE
OUT_DIR = os.path.join(BASE_DIR, "hasil")


def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        print(f"Gagal membuka file kalibrasi: {path}")
        sys.exit(1)

    cal = {}
    keys = ["mtx_left", "dist_left", "mtx_right", "dist_right", "R", "T"]
    for k in keys:
        cal[k] = fs.getNode(k).mat()

    img_size = fs.getNode("image_size").mat().flatten()
    cal["size"] = (int(img_size[0]), int(img_size[1]))
    fs.release()
    return cal


class StereoRig:
    def __init__(self, cal, num_disp=128, block_size=5):
        self.cal = cal
        self.size = cal["size"]

        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            cal["mtx_left"], cal["dist_left"],
            cal["mtx_right"], cal["dist_right"],
            self.size, cal["R"], cal["T"],
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0
        )

        self.R1 = R1
        self.R2 = R2
        self.P1 = P1
        self.P2 = P2
        self.Q = Q

        self.map_l = cv2.initUndistortRectifyMap(
            cal["mtx_left"], cal["dist_left"], R1, P1, self.size, cv2.CV_16SC2
        )
        self.map_r = cv2.initUndistortRectifyMap(
            cal["mtx_right"], cal["dist_right"], R2, P2, self.size, cv2.CV_16SC2
        )

        self.baseline = float(np.linalg.norm(cal["T"]))
        self.focal = float(P1[0, 0])

        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=block_size,
            P1=8 * 3 * block_size * block_size,
            P2=32 * 3 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def rectify(self, left, right):
        rect_l = cv2.remap(left, self.map_l[0], self.map_l[1], cv2.INTER_LINEAR)
        rect_r = cv2.remap(right, self.map_r[0], self.map_r[1], cv2.INTER_LINEAR)
        return rect_l, rect_r

    def compute_disparity(self, rect_l, rect_r):
        gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
        disp = self.sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
        return cv2.medianBlur(disp, 5)

    def reproject_3d(self, disp):
        pts = cv2.reprojectImageTo3D(disp, self.Q, handleMissingValues=True)
        valid = (
            (disp > 1.0)
            & np.isfinite(pts).all(axis=2)
            & (pts[:, :, 2] > 0)
            & (pts[:, :, 2] < 2000)
        )
        return pts, valid


def open_video_pair(args, size):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"Tidak bisa membuka video: {args.video}")
            sys.exit(1)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        def read_frame():
            ok, frame = cap.read()
            if not ok:
                return False, None, None
            mid = frame.shape[1] // 2
            left = cv2.resize(frame[:, :mid], size)
            right = cv2.resize(frame[:, mid:], size)
            return True, left, right

        return read_frame, cap.release, fps, total

    if not args.left_video or not args.right_video:
        print("Masukkan --video atau pasangan --left-video dan --right-video")
        sys.exit(1)

    cap_l = cv2.VideoCapture(args.left_video)
    cap_r = cv2.VideoCapture(args.right_video)
    if not cap_l.isOpened() or not cap_r.isOpened():
        print("Tidak bisa membuka video kiri atau kanan")
        sys.exit(1)

    if args.swap:
        cap_l, cap_r = cap_r, cap_l

    fps = cap_l.get(cv2.CAP_PROP_FPS) or 30
    total = int(min(cap_l.get(cv2.CAP_PROP_FRAME_COUNT), cap_r.get(cv2.CAP_PROP_FRAME_COUNT)))

    def read_frame():
        ok_l, left = cap_l.read()
        ok_r, right = cap_r.read()
        if not ok_l or not ok_r:
            return False, None, None
        return True, cv2.resize(left, size), cv2.resize(right, size)

    def release_all():
        cap_l.release()
        cap_r.release()

    return read_frame, release_all, fps, total


def record_video(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    cap_l = cv2.VideoCapture(args.left_cam, cv2.CAP_DSHOW)
    cap_r = cv2.VideoCapture(args.right_cam, cv2.CAP_DSHOW)

    for cap in (cap_l, cap_r):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_l = None
    writer_r = None
    recording = False

    print("Tekan SPASI untuk mulai/stop rekam, tekan q untuk keluar")
    while True:
        cap_l.grab()
        cap_r.grab()
        ok_l, frame_l = cap_l.retrieve()
        ok_r, frame_r = cap_r.retrieve()

        if not ok_l or not ok_r:
            print("Gagal membaca kamera")
            break

        if recording:
            writer_l.write(frame_l)
            writer_r.write(frame_r)

        preview = np.hstack([frame_l, frame_r]).copy()
        status = "REC" if recording else "STANDBY"
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow("Record stereo", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if not recording:
                writer_l = cv2.VideoWriter(os.path.join(OUT_DIR, "left.mp4"), fourcc, 30, (640, 480))
                writer_r = cv2.VideoWriter(os.path.join(OUT_DIR, "right.mp4"), fourcc, 30, (640, 480))
                recording = True
            else:
                recording = False
                writer_l.release()
                writer_r.release()
                print("Video tersimpan di", OUT_DIR)
        elif key == ord("q"):
            break

    if recording:
        writer_l.release()
        writer_r.release()

    cap_l.release()
    cap_r.release()
    cv2.destroyAllWindows()


def hitung_error_baris(img_a, img_b, max_pairs=400):
    orb = cv2.ORB_create(4000)
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    kp_a, desc_a = orb.detectAndCompute(gray_a, None)
    kp_b, desc_b = orb.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None:
        return None, None, 0, []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(desc_a, desc_b, k=2)

    good = []
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance:
            good.append(pair[0])
    good.sort(key=lambda g: g.distance)

    pairs = []
    for g in good:
        pt_a = kp_a[g.queryIdx].pt
        pt_b = kp_b[g.trainIdx].pt
        if 0 <= pt_a[0] - pt_b[0] <= 150 and abs(pt_a[1] - pt_b[1]) < 40:
            pairs.append((pt_a, pt_b))
            if len(pairs) >= max_pairs:
                break

    if not pairs:
        return None, None, 0, []

    dy = np.array([abs(p[0][1] - p[1][1]) for p in pairs])
    median_dy = float(np.median(dy))
    persen_ok = float(np.mean(dy <= 2.0) * 100)
    return median_dy, persen_ok, len(pairs), pairs


def draw_epipolar_lines(img):
    out = img.copy()
    for y in range(20, out.shape[0], 30):
        cv2.line(out, (0, y), (out.shape[1], y), (0, 255, 0), 1)
    return out


def check_rectify(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    rig = StereoRig(load_calibration(args.yaml))
    read_frame, release, _, _ = open_video_pair(args, rig.size)

    frame_l = None
    frame_r = None
    for _ in range(args.frame):
        ok, frame_l, frame_r = read_frame()
        if not ok:
            print("Video lebih pendek dari --frame yang diminta")
            sys.exit(1)

    rect_l, rect_r = rig.rectify(frame_l, frame_r)

    e0, p0, n0, _ = hitung_error_baris(frame_l, frame_r)
    e1, p1, n1, pairs = hitung_error_baris(rect_l, rect_r)

    print(f"Sebelum rectify: median dy = {e0} px, <=2px = {p0}%, n = {n0}")
    print(f"Sesudah rectify: median dy = {e1} px, <=2px = {p1}%, n = {n1}")
    print(f"Focal rectified = {rig.focal:.1f} px, focal kiri asli = {rig.cal['mtx_left'][0, 0]:.1f} px, baseline = {rig.baseline:.2f} cm")

    before = np.hstack([draw_epipolar_lines(frame_l), draw_epipolar_lines(frame_r)])
    after = np.hstack([draw_epipolar_lines(rect_l), draw_epipolar_lines(rect_r)])

    width = rect_l.shape[1]
    for pt_a, pt_b in pairs[:25]:
        color = tuple(int(v) for v in np.random.randint(60, 255, 3))
        p1 = (int(pt_a[0]), int(pt_a[1]))
        p2 = (int(pt_b[0]) + width, int(pt_b[1]))
        cv2.circle(after, p1, 4, color, -1)
        cv2.circle(after, p2, 4, color, -1)
        cv2.line(after, p1, p2, color, 1)

    lbl_before = f"SEBELUM rectify (median dy={e0:.2f}px)" if e0 is not None else "SEBELUM"
    lbl_after = f"SESUDAH rectify (median dy={e1:.2f}px)" if e1 is not None else "SESUDAH"
    cv2.putText(before, lbl_before, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(after, lbl_after, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imwrite(os.path.join(OUT_DIR, "rectify_sebelum.png"), before)
    cv2.imwrite(os.path.join(OUT_DIR, "rectify_sesudah.png"), after)
    print("Hasil rectify disimpan di", OUT_DIR)

    cv2.imshow("Sebelum", before)
    cv2.imshow("Sesudah", after)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    release()


def segment_person(depth_z, valid, args, obj_box=None):
    mask = valid & (depth_z > args.min_depth) & (depth_z < args.max_depth)
    if np.count_nonzero(mask) < 3000:
        return None, None

    hist_mask = mask
    obj_cx = None
    if obj_box is not None and obj_box[2] > 0:
        bx, _, bw, _ = obj_box
        obj_cx = bx + bw // 2
        x0 = max(0, obj_cx - 100)
        x1 = min(depth_z.shape[1], obj_cx + 100)
        strip = np.zeros_like(mask)
        strip[:, x0:x1] = True
        if np.count_nonzero(mask & strip) >= 1500:
            hist_mask = mask & strip

    bins = np.arange(args.min_depth, args.max_depth + 5, 5)
    hist, edges = np.histogram(depth_z[hist_mask], bins=bins)
    smooth_hist = np.convolve(hist, np.ones(3), "same")
    peak_idx = int(np.argmax(smooth_hist))
    z_person = edges[peak_idx] + 2.5

    sel = (mask & (np.abs(depth_z - z_person) < args.person_tol)).astype(np.uint8) * 255
    sel = cv2.morphologyEx(sel, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    sel = cv2.morphologyEx(sel, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sel, connectivity=8)
    if num_labels <= 1:
        return None, None

    best_idx = None
    if obj_cx is not None:
        candidates = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            left_x = stats[i, cv2.CC_STAT_LEFT]
            width = stats[i, cv2.CC_STAT_WIDTH]
            if area >= 4000 and (left_x - 30) <= obj_cx <= (left_x + width + 30):
                candidates.append(i)
        if candidates:
            best_idx = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])

    if best_idx is None:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[largest, cv2.CC_STAT_AREA] < 4000:
            return None, None
        best_idx = largest

    return labels == best_idx, z_person


def measure_person(pts, mask, disp, rig):
    ys, xs = np.nonzero(mask)
    x0, x1 = xs.min(), xs.max()
    cx = np.median(xs)
    half_band = max(10, 0.25 * (x1 - x0))

    center_col = np.abs(xs - cx) < half_band
    y_top = ys[center_col].min()

    head_mask = np.zeros_like(mask)
    head_mask[y_top:y_top + 6, :] = mask[y_top:y_top + 6, :]
    head_mask[:, :int(cx - half_band)] = False
    head_mask[:, int(cx + half_band):] = False

    y_bot = ys.max()
    foot_mask = np.zeros_like(mask)
    foot_mask[max(0, y_bot - 6):y_bot + 1, :] = mask[max(0, y_bot - 6):y_bot + 1, :]

    if head_mask.sum() < 5 or foot_mask.sum() < 5:
        return None

    head_pt = np.median(pts[head_mask], axis=0)
    foot_pt = np.median(pts[foot_mask], axis=0)
    height_cm = float(np.linalg.norm(head_pt - foot_pt))
    d_med = float(np.median(disp[mask]))

    return {
        "H": height_cm,
        "Z": rig.focal * rig.baseline / d_med,
        "disp": d_med,
        "bbox": (int(x0), int(y_top), int(x1 - x0), int(y_bot - y_top)),
        "cut": bool(y_bot >= mask.shape[0] - 3),
        "head": head_pt,
        "foot": foot_pt,
    }


def measure_object(pts, valid, disp, box, args, rig):
    img_h, img_w = valid.shape
    x, y, w, h = [int(v) for v in box]
    x = max(0, x)
    y = max(0, y)
    w = min(w, img_w - x)
    h = min(h, img_h - y)

    if w < 5 or h < 5:
        return None

    roi_pts = pts[y:y + h, x:x + w]
    roi_valid = valid[y:y + h, x:x + w]
    cloud = roi_pts[roi_valid]
    if len(cloud) < 150:
        return None

    z_front = np.percentile(cloud[:, 2], 15)
    keep = (cloud[:, 2] >= z_front - 5) & (cloud[:, 2] <= z_front + args.obj_depth)
    cloud = cloud[keep]
    if len(cloud) < 150:
        return None

    center = np.median(cloud, axis=0)
    centered = cloud - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T

    dims = np.percentile(proj, 97, axis=0) - np.percentile(proj, 3, axis=0)
    dims = np.sort(dims)[::-1]

    roi_disp = disp[y:y + h, x:x + w][roi_valid][keep]
    d_med = float(np.median(roi_disp))

    return {
        "P": float(dims[0]),
        "L": float(dims[1]),
        "T": float(dims[2]),
        "Z": rig.focal * rig.baseline / d_med,
        "disp": d_med,
    }


def init_tracker():
    options = [
        (cv2, "TrackerCSRT_create"),
        (cv2, "TrackerKCF_create"),
        (cv2, "TrackerMIL_create"),
    ]
    if hasattr(cv2, "legacy"):
        options += [
            (cv2.legacy, "TrackerCSRT_create"),
            (cv2.legacy, "TrackerKCF_create"),
            (cv2.legacy, "TrackerMIL_create"),
        ]

    for module, fn_name in options:
        if hasattr(module, fn_name):
            return getattr(module, fn_name)()
    return None


def draw_text(img, text, pos, scale=0.55, color=(255, 255, 255), thickness=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def print_summary(label, values, gt=None):
    arr = np.array(values, dtype=float)
    if arr.size == 0:
        print(f"{label}: tidak ada data")
        return ""

    med = float(np.median(arr))
    std = float(arr.std())
    line = f"{label}: median {med:.2f} cm (std {std:.2f}, n={arr.size})"
    if gt is not None:
        diff = med - gt
        err_pct = abs(diff) / gt * 100
        line += f" | asli {gt:.2f} cm | selisih {diff:+.2f} cm ({err_pct:.1f}%)"
    print(line)
    return line


def run_measure(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    rig = StereoRig(load_calibration(args.yaml), num_disp=args.num_disp)
    print(f"Baseline: {rig.baseline:.2f} cm | Focal: {rig.focal:.1f} px | Resolusi: {rig.size}")

    read_frame, release, fps, total = open_video_pair(args, rig.size)
    print(f"Total frame: {total} ({total / fps:.1f} detik @ {fps:.0f} fps)")

    for _ in range(max(0, args.start_frame - 1)):
        ok, _, _ = read_frame()
        if not ok:
            print(f"Video lebih pendek dari start-frame ({args.start_frame})")
            sys.exit(1)

    ok, frame_l, frame_r = read_frame()
    if not ok:
        print("Video kosong")
        sys.exit(1)

    rect_l, rect_r = rig.rectify(frame_l, frame_r)

    if args.obj_roi:
        box = tuple(int(v) for v in args.obj_roi)
    else:
        print("Pilih kotak ROI objek, lalu tekan ENTER atau SPASI")
        box = tuple(int(v) for v in cv2.selectROI("Pilih objek", rect_l, False))
        cv2.destroyWindow("Pilih objek")

    if box[2] == 0 or box[3] == 0:
        print("ROI objek belum dipilih")
        sys.exit(1)

    tracker = init_tracker()
    if tracker is not None:
        tracker.init(rect_l, box)
    else:
        print("Tracker tidak tersedia, ROI objek dibuat statis")

    out_video_path = os.path.join(OUT_DIR, "hasil_pengukuran.mp4")
    writer = cv2.VideoWriter(
        out_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (rig.size[0] * 2, rig.size[1])
    )

    csv_path = os.path.join(OUT_DIR, "hasil_pengukuran.csv")
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "tinggi_orang_cm", "jarak_orang_cm", "disp_orang_px",
        "obj_P_cm", "obj_L_cm", "obj_T_cm", "jarak_obj_cm", "disp_obj_px"
    ])

    history = {"H": [], "Zp": [], "P": [], "L": [], "T": [], "Zo": []}
    frame_idx = max(0, args.start_frame - 1)
    start_time = time.time()
    is_first = True

    while True:
        if not is_first:
            ok, frame_l, frame_r = read_frame()
            if not ok:
                break
            rect_l, rect_r = rig.rectify(frame_l, frame_r)
            if tracker is not None:
                tracked, new_box = tracker.update(rect_l)
                if tracked:
                    box = tuple(int(v) for v in new_box)
        is_first = False

        frame_idx += 1
        if args.end_frame and frame_idx > args.end_frame:
            break
        if frame_idx % args.step != 0:
            continue

        disp = rig.compute_disparity(rect_l, rect_r)
        pts, valid = rig.reproject_3d(disp)
        depth_z = pts[:, :, 2]
        vis = rect_l.copy()

        pmask, _ = segment_person(depth_z, valid, args, obj_box=box)
        person = measure_person(pts, pmask, disp, rig) if pmask is not None else None
        obj = measure_object(pts, valid, disp, box, args, rig)

        row = [frame_idx, "", "", "", "", "", "", "", ""]

        if person is not None:
            px, py, pw, ph = person["bbox"]
            contours, _ = cv2.findContours(pmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (0, 255, 0), 1)
            cv2.rectangle(vis, (px, py), (px + pw, py + ph), (0, 255, 0), 2)

            history["H"].append(person["H"])
            history["Zp"].append(person["Z"])
            recent_h = np.median(history["H"][-9:])

            draw_text(vis, f"ORANG  Tinggi: {recent_h:.1f} cm", (10, 25), 0.6, (0, 255, 0), 2)
            draw_text(vis, f"       Jarak : {person['Z']:.0f} cm (d={person['disp']:.1f}px)", (10, 48), 0.55, (0, 255, 0))
            if person["cut"]:
                draw_text(vis, "! kaki terpotong frame", (10, 70), 0.5, (0, 0, 255))

            row[1] = f"{person['H']:.2f}"
            row[2] = f"{person['Z']:.1f}"
            row[3] = f"{person['disp']:.2f}"
        else:
            draw_text(vis, "Orang tidak terdeteksi", (10, 25), 0.6, (0, 0, 255), 2)

        bx, by, bw, bh = box
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 165, 255), 2)

        if obj is not None:
            history["P"].append(obj["P"])
            history["L"].append(obj["L"])
            history["T"].append(obj["T"])
            history["Zo"].append(obj["Z"])

            draw_text(
                vis,
                f"OBJEK  P x L x T: {obj['P']:.1f} x {obj['L']:.1f} x {obj['T']:.1f} cm",
                (10, rig.size[1] - 32), 0.55, (0, 200, 255), 2
            )
            draw_text(
                vis,
                f"       Jarak: {obj['Z']:.0f} cm (d={obj['disp']:.1f}px)",
                (10, rig.size[1] - 12), 0.55, (0, 200, 255)
            )

            row[4] = f"{obj['P']:.2f}"
            row[5] = f"{obj['L']:.2f}"
            row[6] = f"{obj['T']:.2f}"
            row[7] = f"{obj['Z']:.1f}"
            row[8] = f"{obj['disp']:.2f}"

        csv_writer.writerow(row)

        disp_vis = cv2.applyColorMap(cv2.convertScaleAbs(disp, alpha=255.0 / args.num_disp), cv2.COLORMAP_JET)
        disp_vis[~valid] = 0
        combined = np.hstack([vis, disp_vis])
        writer.write(combined)

        if not args.no_show:
            cv2.imshow("Pengukuran", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

        if frame_idx % 30 == 0:
            elapsed = time.time() - start_time
            print(f"frame {frame_idx}/{total} ({frame_idx / elapsed:.1f} fps)")

    writer.release()
    csv_file.close()
    release()
    cv2.destroyAllWindows()

    print("\nHasil akhir (median seluruh frame):")
    gt_obj = args.gt_obj if args.gt_obj else [None, None, None]
    summary_lines = [
        print_summary("Tinggi orang", history["H"], args.gt_height),
        print_summary("Jarak orang", history["Zp"]),
        print_summary("Objek - Panjang", history["P"], gt_obj[0]),
        print_summary("Objek - Lebar", history["L"], gt_obj[1]),
        print_summary("Objek - Tinggi", history["T"], gt_obj[2]),
        print_summary("Jarak objek", history["Zo"]),
    ]

    summary_path = os.path.join(OUT_DIR, "ringkasan_evaluasi.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    print("Output tersimpan di:", OUT_DIR)


def add_source_args(parser):
    parser.add_argument("--yaml", default=DEFAULT_YAML)
    parser.add_argument("--video")
    parser.add_argument("--left-video")
    parser.add_argument("--right-video")
    parser.add_argument("--swap", action="store_true")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record")
    p_rec.add_argument("--left-cam", type=int, default=1)
    p_rec.add_argument("--right-cam", type=int, default=2)

    p_rect = sub.add_parser("rectify")
    add_source_args(p_rect)
    p_rect.add_argument("--frame", type=int, default=30)

    p_meas = sub.add_parser("measure")
    add_source_args(p_meas)
    p_meas.add_argument("--obj-roi", type=int, nargs=4)
    p_meas.add_argument("--gt-height", type=float)
    p_meas.add_argument("--gt-obj", type=float, nargs=3)
    p_meas.add_argument("--min-depth", type=float, default=60)
    p_meas.add_argument("--max-depth", type=float, default=350)
    p_meas.add_argument("--person-tol", type=float, default=45)
    p_meas.add_argument("--obj-depth", type=float, default=15)
    p_meas.add_argument("--num-disp", type=int, default=128)
    p_meas.add_argument("--start-frame", type=int, default=1)
    p_meas.add_argument("--end-frame", type=int, default=0)
    p_meas.add_argument("--step", type=int, default=1)
    p_meas.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    if args.cmd == "record":
        record_video(args)
    elif args.cmd == "rectify":
        check_rectify(args)
    elif args.cmd == "measure":
        run_measure(args)


if __name__ == "__main__":
    main()
