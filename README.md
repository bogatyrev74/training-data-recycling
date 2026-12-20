# Learning from garbage: recycling AI training data

**Full article (German): [bogatyrev.de/recycling.html](https://bogatyrev.de/recycling.html)**

Before training, data is filtered, shortened and cut off. Part of this waste is useful, as long as the
model is told that it is waste. Three small experiments:

- `router.py`: a filter that records the **reason** and derives a use from it, instead of only yes or no.
- `garbage_class.py`: garbage as a class of its own. Accuracy stays at 99.9 %, but the share of junk that is
  confidently taken for real drops from 94.4 % to 0.0 %. The test junk comes from the same source as the
  training junk, so real results will be less smooth.
- `regrow.py`: pruned weights may come back. Test error 1.142 instead of 2.007 in this run. In the post, this
  was better in 17 of 20 runs and worse in 3.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python router.py
python garbage_class.py
python regrow.py
```

Personal data, illegal content and test data do belong in the bin.

## License

[MIT](LICENSE) · Alexander Bogatyrev · [bogatyrev.de](https://bogatyrev.de)
