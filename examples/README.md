# Import format

One CSV, one row per item. Keep the header row.

- `kind`: task1, task2, speaking, listening or reading
- `band`: the real examiner band. With a band, the row becomes an examiner-scored sample. Without one, it becomes a practice test.
- Criterion columns are optional: TA (Task 1), TR (Task 2), CC, LR, GRA, FC, P. Fill them in if you have them, because the correction gets more precise.
- `audio`: for speaking, the path to the recording. A path without a leading / is read from the `data` folder.
- `answers` and `key`: for listening and reading, separated by semicolons.

Only use bands given by real examiners or qualified teachers. Bands from another AI would teach the app that AI's mistakes.
