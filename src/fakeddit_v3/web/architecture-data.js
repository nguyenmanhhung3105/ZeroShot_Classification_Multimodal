/* Model-specific authored layouts. */
window.ProjectArchitecture = {
  "zero": {
    "title": "Zero-shot ảnh–tiêu đề",
    "subtitle": "Hai luồng mã hóa song song · hợp nhất tại điểm phân loại",
    "scope": "Được worker native khởi tạo; chưa xác nhận một phiên GPU thực tế trong lượt làm việc này.",
    "sources": [
      "src/fakeddit_v3/zero_demo.py:FrozenPromptHead.predict",
      "src/fakeddit_v3/demo_worker.py:run"
    ],
    "modules": [
      {
        "id": "visual",
        "n": "01",
        "title": "NHÁNH THỊ GIÁC",
        "color": "blue",
        "box": [
          40,
          165,
          860,
          205
        ],
        "stage": 0,
        "nodes": [
          [
            "image",
            70,
            235,
            205,
            100,
            "Ảnh bài đăng",
            "RGB · xoay theo EXIF"
          ],
          [
            "vision",
            350,
            235,
            270,
            100,
            "Image encoder",
            "MetaCLIP2 đóng băng"
          ],
          [
            "v",
            700,
            235,
            170,
            100,
            "Vector ảnh v",
            "L2 normalization"
          ]
        ]
      },
      {
        "id": "language",
        "n": "01",
        "title": "NHÁNH NGÔN NGỮ",
        "color": "mint",
        "box": [
          40,
          425,
          860,
          205
        ],
        "stage": 0,
        "nodes": [
          [
            "title",
            70,
            495,
            205,
            100,
            "Tiêu đề gốc",
            "Giữ ngôn ngữ gốc"
          ],
          [
            "text",
            350,
            495,
            270,
            100,
            "Text encoder",
            "Cùng tokenizer"
          ],
          [
            "t",
            700,
            495,
            170,
            100,
            "Vector chữ t",
            "L2 normalization"
          ]
        ]
      },
      {
        "id": "prompts",
        "n": "03",
        "title": "NGỮ NGHĨA NHÃN",
        "color": "purple",
        "box": [
          85,
          700,
          770,
          200
        ],
        "stage": 2,
        "nodes": [
          [
            "bank",
            115,
            770,
            275,
            76,
            "Mô tả các lớp",
            "Mã hóa bằng text encoder"
          ],
          [
            "anchors",
            490,
            770,
            335,
            100,
            "Prototype theo task",
            "unit(mean(prompt embeddings))"
          ]
        ]
      },
      {
        "id": "decision",
        "n": "04",
        "title": "HỢP NHẤT VÀ QUYẾT ĐỊNH",
        "color": "gold",
        "box": [
          980,
          230,
          570,
          565
        ],
        "stage": 3,
        "nodes": [
          [
            "cos",
            1020,
            305,
            235,
            100,
            "Cosine ảnh",
            "sI = v · aIᵀ"
          ],
          [
            "cost",
            1290,
            305,
            225,
            100,
            "Cosine tiêu đề",
            "sT = t · aTᵀ"
          ],
          [
            "fusion",
            1140,
            465,
            270,
            100,
            "Fusion cố định",
            "z = 0,75 sI + 0,25 sT"
          ],
          [
            "decision",
            1100,
            650,
            355,
            100,
            "Softmax → nhãn",
            "Task 2-way / 6-way độc lập"
          ]
        ]
      }
    ],
    "edges": [
      [
        "image",
        "vision",
        1
      ],
      [
        "vision",
        "v",
        1
      ],
      [
        "title",
        "text",
        1
      ],
      [
        "text",
        "t",
        1
      ],
      [
        "bank",
        "anchors",
        2
      ],
      [
        "v",
        "cos",
        3
      ],
      [
        "t",
        "cost",
        3
      ],
      [
        "anchors",
        "cos",
        3
      ],
      [
        "anchors",
        "cost",
        3
      ],
      [
        "cos",
        "fusion",
        4
      ],
      [
        "cost",
        "fusion",
        4
      ],
      [
        "fusion",
        "decision",
        5
      ]
    ],
    "cards": [],
    "steps": [
      "Nhận ảnh và tiêu đề",
      "Mã hóa thành embedding",
      "Tạo prototype theo task",
      "Chấm điểm hai nhánh",
      "Fusion 0,75 / 0,25",
      "Chọn nhãn và trạng thái"
    ],
    "layout": "dual-encoder",
    "nodeStyles": {
      "image": "image",
      "title": "document",
      "vision": "encoder",
      "text": "encoder",
      "v": "vector",
      "t": "vector",
      "bank": "stack",
      "anchors": "database",
      "cos": "circle",
      "cost": "circle",
      "fusion": "hexagon",
      "decision": "result"
    },
    "annotations": [
      {
        "box": [
          985,
          825,
          565,
          65
        ],
        "text": "Không fit classifier bằng nhãn Fakeddit; cộng logit trước softmax.",
        "color": "gold"
      }
    ]
  },
  "contextual": {
    "title": "Contextual zero-shot",
    "subtitle": "Prior theo task → thích nghi theo batch không nhãn → fusion",
    "scope": "Có trong pipeline đánh giá cuối; notebook native hiện tại chưa nạp scorer/context này.",
    "sources": [
      "src/fakeddit_v3/zero_context.py:ContextualZeroHead.predict_batch",
      "configs/fakeddit_v3/zero_context_candidate_v2.json",
      "tools/final_engine.py:predict"
    ],
    "modules": [
      {
        "id": "embedding",
        "n": "01",
        "title": "01 · BIỂU DIỄN CHUNG",
        "color": "blue",
        "box": [
          35,
          140,
          400,
          310
        ],
        "stage": 0,
        "nodes": [
          [
            "pairs",
            65,
            210,
            340,
            85,
            "Nhóm ảnh–tiêu đề",
            "Query không có ground truth"
          ],
          [
            "joint",
            65,
            335,
            340,
            85,
            "Embedding kết hợp",
            "q = [√0,75 v; √0,25 t]"
          ]
        ]
      },
      {
        "id": "prior",
        "n": "03",
        "title": "02 · NGUỒN THÔNG TIN CỐ ĐỊNH",
        "color": "purple",
        "box": [
          35,
          510,
          400,
          370
        ],
        "stage": 2,
        "nodes": [
          [
            "prior",
            65,
            585,
            340,
            105,
            "Prior theo task",
            "Prompt 2-way / nhánh prior 6-way"
          ],
          [
            "anchor",
            65,
            745,
            340,
            105,
            "Anchors đã khóa",
            "Không cập nhật từ nhãn query"
          ]
        ]
      },
      {
        "id": "context",
        "n": "04",
        "title": "03 · THÍCH NGHI KHÔNG NHÃN",
        "color": "mint",
        "box": [
          510,
          220,
          610,
          575
        ],
        "stage": 3,
        "nodes": [
          [
            "group",
            555,
            310,
            520,
            190,
            "Không gian batch query",
            "Vị trí embedding cố định; điểm gán mềm thay đổi"
          ],
          [
            "stata",
            605,
            600,
            420,
            125,
            "Posterior StatA",
            "Prior + thống kê nhóm + grouping seed"
          ]
        ]
      },
      {
        "id": "output",
        "n": "06",
        "title": "04 · KẾT HỢP VÀ DỰ ĐOÁN",
        "color": "rose",
        "box": [
          1195,
          330,
          370,
          510
        ],
        "stage": 5,
        "nodes": [
          [
            "base",
            1225,
            405,
            310,
            90,
            "Nhánh cơ sở",
            "p_base theo cấu hình"
          ],
          [
            "mix",
            1225,
            560,
            310,
            110,
            "Fusion theo w",
            "(1 − w)p_base + w p_context"
          ],
          [
            "scores",
            1225,
            730,
            310,
            80,
            "Nhãn 2-way / 6-way",
            "Chọn trực tiếp theo task"
          ]
        ]
      }
    ],
    "edges": [
      [
        "pairs",
        "joint",
        1
      ],
      [
        "joint",
        "group",
        3
      ],
      [
        "prior",
        "stata",
        4
      ],
      [
        "anchor",
        "stata",
        4
      ],
      [
        "group",
        "stata",
        4
      ],
      [
        "stata",
        "mix",
        5
      ],
      [
        "base",
        "mix",
        5
      ],
      [
        "mix",
        "scores",
        6
      ]
    ],
    "cards": [],
    "steps": [
      "Nhóm ảnh–tiêu đề",
      "Embedding đa phương thức",
      "Prior và anchors",
      "Nhóm query không nhãn",
      "Posterior StatA",
      "Fusion theo cấu hình",
      "Nhãn theo task"
    ],
    "layout": "context-island",
    "nodeStyles": {
      "pairs": "document",
      "joint": "vector",
      "prior": "stack",
      "anchor": "database",
      "group": "scatter",
      "stata": "model",
      "base": "model",
      "mix": "hexagon",
      "scores": "result"
    },
    "annotations": [
      {
        "box": [
          540,
          815,
          570,
          72
        ],
        "text": "Cùng một query có thể nhận điểm khác khi batch/context thay đổi.",
        "color": "mint"
      }
    ]
  },
  "few": {
    "title": "Few-shot prior và shared covariance",
    "subtitle": "Học từ support ở tầng trên · suy luận một mẫu mới ở tầng dưới",
    "scope": "Final runner có head riêng cho cả hai task. Worker bundle hiện tại chỉ hỗ trợ 6-way và cần bundle được nạp.",
    "sources": [
      "src/fakeddit_v3/binary_first.py:fit_stage",
      "src/fakeddit_v3/block_heads.py:fit_prompt_prior, fit_shared_covariance",
      "tools/final_engine.py:predict"
    ],
    "modules": [
      {
        "id": "support",
        "n": "01",
        "title": "01 · DỮ LIỆU HỌC",
        "color": "gold",
        "box": [
          40,
          190,
          310,
          345
        ],
        "stage": 0,
        "nodes": [
          [
            "support",
            70,
            265,
            250,
            125,
            "Support train",
            "Có nhãn; encoder đóng băng"
          ],
          [
            "prompt",
            70,
            430,
            250,
            75,
            "Prior prompt",
            "Mô tả lớp ảnh / tiêu đề"
          ]
        ]
      },
      {
        "id": "estimators",
        "n": "03",
        "title": "02 · HỌC HAI ESTIMATOR",
        "color": "purple",
        "box": [
          420,
          190,
          695,
          345
        ],
        "stage": 2,
        "nodes": [
          [
            "priorhead",
            455,
            285,
            295,
            180,
            "Head có prior",
            "Học ΔW quanh prior W0"
          ],
          [
            "cov",
            785,
            285,
            295,
            180,
            "Shared covariance",
            "Mean lớp + covariance co"
          ]
        ]
      },
      {
        "id": "fold",
        "n": "04",
        "title": "03 · CHỐT HEAD PHỤC VỤ",
        "color": "mint",
        "box": [
          1185,
          235,
          375,
          280
        ],
        "stage": 3,
        "nodes": [
          [
            "combine",
            1215,
            320,
            315,
            150,
            "Affine head đã gộp",
            "W_eff = 0,9 W_A + 0,1 s W_B"
          ]
        ]
      },
      {
        "id": "inference",
        "n": "04",
        "title": "04 · SUY LUẬN BÀI ĐĂNG MỚI",
        "color": "blue",
        "box": [
          40,
          660,
          1075,
          230
        ],
        "stage": 3,
        "nodes": [
          [
            "post",
            70,
            740,
            235,
            115,
            "Ảnh + tiêu đề",
            "MetaCLIP2 đóng băng"
          ],
          [
            "relation",
            355,
            740,
            330,
            115,
            "Feature h",
            "[v; t; |v−t|; v⊙t; v·t]"
          ],
          [
            "affine",
            735,
            740,
            345,
            115,
            "Head affine",
            "z = W_eff h + b"
          ]
        ]
      },
      {
        "id": "result",
        "n": "05",
        "title": "05 · ĐẦU RA",
        "color": "rose",
        "box": [
          1185,
          660,
          375,
          230
        ],
        "stage": 4,
        "nodes": [
          [
            "cal",
            1215,
            735,
            315,
            125,
            "Hiệu chuẩn & nhãn",
            "Temperature / review đúng classifier"
          ]
        ]
      }
    ],
    "edges": [
      [
        "support",
        "priorhead",
        2
      ],
      [
        "prompt",
        "priorhead",
        2
      ],
      [
        "support",
        "cov",
        2
      ],
      [
        "priorhead",
        "combine",
        3
      ],
      [
        "cov",
        "combine",
        3
      ],
      [
        "post",
        "relation",
        1
      ],
      [
        "relation",
        "affine",
        3
      ],
      [
        "combine",
        "affine",
        3
      ],
      [
        "affine",
        "cal",
        4
      ]
    ],
    "cards": [],
    "steps": [
      "Nhận bài đăng và support đã chốt",
      "Embedding và feature quan hệ",
      "Fit hai estimator trên support",
      "Fold và tính logit",
      "Hiệu chuẩn và nhãn"
    ],
    "layout": "fit-then-serve",
    "nodeStyles": {
      "support": "database",
      "prompt": "stack",
      "priorhead": "model",
      "cov": "model",
      "combine": "model",
      "post": "image",
      "relation": "vector",
      "affine": "hexagon",
      "cal": "result"
    },
    "annotations": [
      {
        "box": [
          40,
          120,
          1520,
          43
        ],
        "text": "FIT · chỉ dùng support train",
        "color": "gold"
      },
      {
        "box": [
          40,
          580,
          1520,
          43
        ],
        "text": "PREDICT · không truyền nhãn của bài đăng mới vào model",
        "color": "blue"
      }
    ],
    "nodeExtras": {
      "priorhead": [
        "W = W0 + ΔW",
        "CE + ||ΔW||² / (2 C n)"
      ],
      "cov": [
        "Σ = (1 − ρ) S + ρ τ I",
        "w_c = Σ⁻¹ μ_c"
      ],
      "combine": [
        "s được tính trên support",
        "Fold cả scaling và bias"
      ]
    }
  },
  "system": {
    "title": "Kiến trúc mô hình tổng thể",
    "subtitle": "Ảnh + tiêu đề → biểu diễn chung → hai hướng phân loại → đầu ra theo task",
    "scope": "Đây là kiến trúc mô hình/thực nghiệm. Notebook demo hiện chỉ nạp baseline native; contextual và head few-shot của final runner chưa được nạp đầy đủ.",
    "sources": [
      "src/fakeddit_v3/encoding.py:MetaCLIPEncoder",
      "src/fakeddit_v3/zero_context.py:ContextualZeroHead",
      "src/fakeddit_v3/binary_first.py:fit_stage",
      "tools/final_engine.py:predict"
    ],
    "modules": [
      {
        "id": "input",
        "n": "01",
        "title": "GIAI ĐOẠN 1 · ĐẦU VÀO",
        "color": "gold",
        "box": [
          35,
          200,
          290,
          470
        ],
        "stage": 0,
        "nodes": [
          [
            "image",
            65,
            285,
            230,
            130,
            "Ảnh bài đăng",
            "RGB / EXIF"
          ],
          [
            "title",
            65,
            485,
            230,
            130,
            "Tiêu đề gốc",
            "Ngôn ngữ gốc"
          ]
        ]
      },
      {
        "id": "representation",
        "n": "02",
        "title": "GIAI ĐOẠN 2 · BIỂU DIỄN",
        "color": "blue",
        "box": [
          390,
          300,
          330,
          270
        ],
        "stage": 1,
        "nodes": [
          [
            "embeddings",
            420,
            380,
            270,
            145,
            "MetaCLIP2 đóng băng",
            "Image encoder + text encoder"
          ]
        ]
      },
      {
        "id": "zero",
        "n": "03",
        "title": "GIAI ĐOẠN 3A · ZERO-SHOT",
        "color": "mint",
        "box": [
          795,
          145,
          405,
          280
        ],
        "stage": 2,
        "nodes": [
          [
            "zero",
            830,
            235,
            335,
            145,
            "Contextual zero-shot",
            "Prior + batch query không nhãn"
          ]
        ]
      },
      {
        "id": "few",
        "n": "03",
        "title": "GIAI ĐOẠN 3B · FEW-SHOT",
        "color": "purple",
        "box": [
          795,
          510,
          405,
          280
        ],
        "stage": 2,
        "nodes": [
          [
            "few",
            830,
            600,
            335,
            145,
            "Head từ support",
            "Prior prompt + shared covariance"
          ]
        ]
      },
      {
        "id": "output",
        "n": "05",
        "title": "GIAI ĐOẠN 4 · ĐẦU RA",
        "color": "rose",
        "box": [
          1275,
          280,
          290,
          420
        ],
        "stage": 4,
        "nodes": [
          [
            "task",
            1305,
            355,
            230,
            115,
            "Task độc lập",
            "2-way hoặc 6-way"
          ],
          [
            "result",
            1305,
            535,
            230,
            125,
            "Nhãn và trạng thái",
            "Temperature / review / evidence"
          ]
        ]
      }
    ],
    "edges": [
      [
        "image",
        "embeddings",
        1
      ],
      [
        "title",
        "embeddings",
        1
      ],
      [
        "embeddings",
        "zero",
        2
      ],
      [
        "embeddings",
        "few",
        2
      ],
      [
        "zero",
        "task",
        3
      ],
      [
        "few",
        "task",
        3
      ],
      [
        "task",
        "result",
        5
      ]
    ],
    "cards": [],
    "steps": [
      "Nhận ảnh và tiêu đề",
      "Embedding đóng băng",
      "Chuẩn bị hai hướng phân loại",
      "Tính điểm theo task",
      "Hiệu chuẩn đúng classifier",
      "Nhãn và trạng thái bằng chứng"
    ],
    "layout": "model-overview",
    "nodeStyles": {
      "image": "image",
      "title": "document",
      "embeddings": "encoder",
      "zero": "scatter",
      "few": "model",
      "task": "hexagon",
      "result": "result"
    },
    "annotations": [
      {
        "box": [
          395,
          665,
          325,
          150
        ],
        "text": "Cùng một backbone. Hai hướng học khác nhau; hai task có đầu ra riêng.",
        "color": "blue"
      },
      {
        "box": [
          795,
          825,
          770,
          68
        ],
        "text": "Baseline native 0,75 ảnh / 0,25 tiêu đề là đối chứng và luồng demo riêng.",
        "color": "mint"
      }
    ],
    "nodeExtras": {
      "few": [
        "h = [v; t; |v−t|; v⊙t; v·t]"
      ]
    }
  }
};
