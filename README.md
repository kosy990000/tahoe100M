# Tahoe-100M → h5ad Converter

HuggingFace의 [Tahoe-100M](https://huggingface.co/datasets/vevotx/Tahoe-100M) 데이터셋을 세포주(cell line)별 `.h5ad` 파일로 변환하는 파이프라인입니다.

## 파일 구조

```
.
├── save_h5ad_by_cellline.py   # 메인 변환 스크립트 (shard 스트리밍 + 병렬 워커)
├── convert_h5_to_h5ad.py      # 중간 .h5 파일 → .h5ad 변환 (단독 실행용)
├── loading_data.ipynb          # AnnData 생성 튜토리얼 노트북
├── tahoe100m_cellline_summary.csv  # 세포주별 요약 정보
└── .gitignore
```

## 파이프라인 개요

```
HuggingFace (3,388 shards)
        ↓  hf_hub_download (shard by shard)
  h5ad_temp/*.h5   (세포주별 임시 파일)
        ↓  convert
    h5ad/*.h5ad    (세포주별 최종 파일)
```

## 사용법

### 1. 의존성 설치

```bash
pip install datasets anndata scipy pandas pyarrow h5py huggingface_hub tqdm
```

### 2. 메인 변환 실행 (멀티 워커)

워커 2개를 병렬로 실행하여 세포주를 분산 처리합니다.

```bash
# 터미널 1
python save_h5ad_by_cellline.py --worker-id 0 --num-workers 2

# 터미널 2
python save_h5ad_by_cellline.py --worker-id 1 --num-workers 2
```

- 각 워커는 `checkpoint_worker{id}.json`에 진행 상황을 저장하므로 중단 후 재실행 시 이어서 처리됩니다.
- 로그는 `run_worker{id}.log`에 기록됩니다.

### 3. 중간 .h5 → .h5ad 변환 (별도 실행 시)

`h5ad_temp/`에 남아 있는 `.h5` 파일만 따로 변환할 경우:

```bash
python convert_h5_to_h5ad.py
```

## 출력

- `h5ad/{cell_line_name}.h5ad` — 세포주별 AnnData 파일
  - `adata.X` : 발현량 행렬 (CSR sparse, float32), shape `(n_cells, 18,068 genes)`
  - `adata.obs` : 셀 메타데이터 (sample, drug, cell_line 정보 포함)
  - `adata.var` : 유전자 메타데이터 (ensembl_id 인덱스)

## 경로 설정

스크립트 상단의 `BASE_DIR`을 환경에 맞게 수정하세요.

```python
BASE_DIR = Path("/data1/project2/shinyoung/tahoe-100M")
```

## 참고

- 논문: [Tahoe-100M bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2025.02.20.639398v1)
- 데이터셋: [vevotx/Tahoe-100M on HuggingFace](https://huggingface.co/datasets/vevotx/Tahoe-100M)
