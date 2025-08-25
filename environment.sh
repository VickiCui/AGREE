conda create -n colqwen python=3.10
conda activate colqwen
pip install -r requirements.txt
cd vidore-benchmark
pip install -e ".[all]"
cd ..