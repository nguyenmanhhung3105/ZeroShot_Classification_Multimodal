/* Số liệu đánh giá cuối (final v3): trung bình ± độ lệch chuẩn (population) trên 5 seed, %. Nguồn: experiment-final-v3-{dev,test}-{2way,6way}.json của web demo. */
window.RESULTS = {
 "test": {
  "2way": {
   "samples": 3000,
   "rows": [
    {
     "key": "zero_shot",
     "name": "Zero-shot contextual",
     "acc": "76,80 ± 0,55",
     "f1": "63,23 ± 0,61",
     "f1v": 63.23,
     "accv": 76.8
    },
    {
     "key": "few_shot",
     "name": "Few-shot",
     "acc": "87,21 ± 0,21",
     "f1": "77,82 ± 0,55",
     "f1v": 77.82,
     "accv": 87.21
    }
   ]
  },
  "6way": {
   "samples": 3000,
   "rows": [
    {
     "key": "zero_shot",
     "name": "Zero-shot contextual",
     "acc": "54,79 ± 0,05",
     "f1": "54,88 ± 0,06",
     "f1v": 54.88,
     "accv": 54.79
    },
    {
     "key": "few_shot",
     "name": "Few-shot",
     "acc": "76,71 ± 0,65",
     "f1": "76,51 ± 0,66",
     "f1v": 76.51,
     "accv": 76.71
    }
   ]
  }
 },
 "dev": {
  "2way": {
   "samples": 3000,
   "rows": [
    {
     "key": "zero_shot",
     "name": "Zero-shot contextual",
     "acc": "76,91 ± 0,34",
     "f1": "64,00 ± 0,32",
     "f1v": 64.0,
     "accv": 76.91
    },
    {
     "key": "few_shot",
     "name": "Few-shot",
     "acc": "88,14 ± 0,42",
     "f1": "79,50 ± 0,89",
     "f1v": 79.5,
     "accv": 88.14
    }
   ]
  },
  "6way": {
   "samples": 3000,
   "rows": [
    {
     "key": "zero_shot",
     "name": "Zero-shot contextual",
     "acc": "54,40 ± 0,06",
     "f1": "54,81 ± 0,07",
     "f1v": 54.81,
     "accv": 54.4
    },
    {
     "key": "few_shot",
     "name": "Few-shot",
     "acc": "76,73 ± 0,59",
     "f1": "76,58 ± 0,60",
     "f1v": 76.58,
     "accv": 76.73
    }
   ]
  }
 }
};
