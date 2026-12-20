# Retraining the model

Data lives outside the repository, by default in a `parking_data/` folder next to it:

- `meta/`: checkout of [MetaPKLot-Dataset](https://github.com/DSBD-Research/MetaPKLot-Dataset) (CNRPark-EXT, a PKLot subset, spot annotations)
- `acpds/rois_gopro.zip`: from [parking-space-occupancy](https://github.com/martin-marek/parking-space-occupancy)

```bash
python training/prepare_dataset.py --max-per-camera 200
python training/make_tiles.py
python training/train.py --preflight
python training/train.py
python training/evaluate.py OLD.pt NEW.pt
```

Training took about an hour on a 16 GB Apple M5 (peak GPU memory 5.6 GB in the preflight).

## Second round: fewer false free spaces

```bash
python training/make_round2.py
python training/train.py --preflight --data-root ../parking_data/yolo_tiles2 --weights STDbest.pt
python training/train.py --data-root ../parking_data/yolo_tiles2 --weights STDbest.pt --lr 2e-4 --epochs 12 --name tiles2_yolo11n
```

`STDbest.pt` must be the round 1 model when these are run. `hard_negatives.json` lists 64
places, reviewed by eye, that are pavement, islands, crossings or road.

## Results

27 held-out ACPDS photos (space found with IoU >= 0.5 and correct class):

| | Original model and app | Round 1 | Round 2 (current) |
| --- | ---: | ---: | ---: |
| Confidence threshold | 0.25 | 0.35 | 0.40 |
| Precision | 0.429 | 0.801 | 0.807 |
| Recall | 0.008 | 0.739 | 0.740 |
| F1 | 0.016 | 0.769 | 0.772 |

Rounds 1 and 2 are practically equal here. Round 2 was chosen because it marked fewer
pavements as free spaces in two campus photos. Some pavements and islands are still
marked as free.
