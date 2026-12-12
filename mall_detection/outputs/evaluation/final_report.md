# AccuTrack Tracker Evaluation Report

## 1. Experimental setup

- YOLO classes: [0]
- YOLO confidence: 0.35
- YOLO IoU: 0.5
- YOLO image size: 480
- source frame step: 2
- detection every N processed frames: 2
- evaluation IoU threshold: 0.5
- dataset/video: Configured by the dataset run; see per-tracker JSON.
- video: C:\Users\DWISHA GADA\Desktop\ipd - Copy\mall_detection\Wildtrack\cam1.mp4
- source frame range: 0 to 398
- sampled frames per tracker: 200
- actual source-frame step: 2
- hardware/device: CPU
- video fps / total source frames: 59.94005994005994 / 125874
- total evaluation wall time (seconds): 617.274
- shared detection cache seconds: None

## 2. Detection settings

YOLO person detections use the settings above. On mapped annotated frames, greedy one-to-one matching accepts IoU ≥ 0.50: precision=TP/(TP+FP), recall=TP/(TP+FN), and F1=2PR/(P+R). Object-set accuracy is TP/(TP+FP+FN); background true negatives are undefined. IDF1 is 2×IDTP/(GT observations+prediction observations), with IDTP assigned one-to-one across GT/local-ID pairs. MOTA=1−(FN+FP+ID switches)/GT observations. An ID switch is a matched GT identity receiving a different local ID at a later labeled sample; fragmentation counts a matched track resuming after a missed labeled sample. Track length counts observed track rows per local ID. FPS is processed sampled frames divided by elapsed evaluator time.

## 3. StrongSORT configuration

Production parameters are read from app.py. This evaluator uses its existing StrongSORT factory (max_age=90, max_cos_dist=0.55); the configured confirmation requires three observations.

## 4. OC-SORT configuration

OC-SORT evaluation settings: `{"delta_t": 3, "det_thresh": 0.35, "inertia": 0.2, "iou_threshold": 0.3, "max_age": 90, "min_conf": 0.1, "min_hits": 1, "use_byte": false}`. Its configured minimum is one hit.

## 5. DeepSORT configuration

DeepSORT uses `deep_sort_realtime` with OSNet crops from AccuTrack: `{"embedder": null, "max_age": 90, "max_cosine_distance": 0.55, "n_init": 1, "nn_budget": 100}`. Its confirmation setting is one observation; unconfirmed and stale tracks are excluded.

## 6. Dataset results

```csv
tracker,precision,recall,f1,accuracy,mota,id_switches,idf1,fragmentation,identity_continuity,unique_local_ids,unique_global_ids,avg_track_length,average_track_length,longest_track,fps,processed_frames,elapsed_seconds,yolo_detections,yolo_calls,total_track_observations,ground_truth_frames,invalid_prediction_boxes
strongsort,0.304636,0.115,0.166969,0.091089,-0.155,3,0.141561,7,0.892857,27,not_available,84.666667,84.666667,195,0.525679,200,380.460428,1231,100,2286,14,0
ocsort,0.303226,0.1175,0.169369,0.09252,-0.16,3,0.144144,8,0.892857,31,not_available,77.548387,77.548387,199,7.142501,200,28.001397,1231,100,2404,14,0
deepsort,0.285714,0.11,0.158845,0.086275,-0.18,6,0.111913,6,0.76,30,not_available,79.333333,79.333333,197,1.028321,200,194.491848,1231,100,2380,14,0
```

| tracker | precision | recall | f1 | idf1 | mota | id_switches | fps | unique_local_ids |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strongsort | 0.304636 | 0.115 | 0.166969 | 0.141561 | -0.155 | 3 | 0.525679 | 27 |
| ocsort | 0.303226 | 0.1175 | 0.169369 | 0.144144 | -0.16 | 3 | 7.142501 | 31 |
| deepsort | 0.285714 | 0.11 | 0.158845 | 0.111913 | -0.18 | 6 | 1.028321 | 30 |

## 7. Real-time results

No real-time sessions are available yet.

## 8. Identity-switch analysis

See `ocsort_identity_events.csv` for observed transitions and possible geometry-based fragmentation events. Events without GT are not confirmed person identity switches.

## 9. Performance/FPS

Dataset elapsed time and FPS appear in the comparison table when a run exists. Real-time FPS is sampled per recorded row.

## 10. Limitations

Wildtrack provides JSON person boxes. Its annotation frame IDs are 10 Hz; the 59.94 Hz video source uses a validated 6× mapping. Only mapped annotated frames also present in the sampled sequence are scored. Of 412 candidate boxes on these frames, 12 out-of-image boxes were rejected; remaining GT boxes are scaled from 1920×1080 to 1060×660. This segment has only 14 scored frames. Sparse annotations limit temporal coverage. ID metrics use tracker-local IDs: the offline single-camera run did not assign shared Global IDs, so cross-camera gallery matching was not measured. Confirmation settings differ by tracker (three versus one observations), so startup effects remain in the scored span. Without valid labels, precision/recall/F1/IDF1/MOTA/ID switches are `not_available`; YOLO detections are never treated as truth. Track count and length are ground-truth-free diagnostics. The cache build failed in this run because the output directory was created too late; each tracker therefore ran the same YOLO settings separately. Reported FPS includes detector and tracker work.

## 11. Final comparison

Best measured GT identity score: **ocsort** (IDF1 0.144). This conclusion is limited to the evaluated video segment and settings.

## Labeling a future sample

For non-Wildtrack clips, export `frame,camera,gt_id,x1,y1,x2,y2` in the evaluator's resized-frame coordinates (1060×660), annotate the exact source frame IDs, then pass the CSV with `--ground-truth`. A small CVAT/Label Studio export can be converted to this schema.
