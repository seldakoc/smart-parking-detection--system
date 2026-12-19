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

Result on 27 held-out ACPDS photos (space found with IoU >= 0.5 and correct class):

| | Previous model and app | New model and app |
| --- | ---: | ---: |
| Precision | 0.429 | 0.801 |
| Recall | 0.008 | 0.739 |
| F1 | 0.016 | 0.769 |

Known weakness: pavements and traffic islands are sometimes marked as free spaces.
