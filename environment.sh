conda create -n agree python=3.10
conda activate agree
pip install -r requirements.txt
cd vidore-benchmark
pip install -e ".[all]"
cd ..
