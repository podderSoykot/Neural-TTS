#!/usr/bin/env bash
set -e
# Download LJSpeech (if not already present)
if [ ! -d "data/raw/LJSpeech-1.1" ]; then
mkdir -p data/raw
cd data/raw
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar xjf LJSpeech-1.1.tar.bz2
cd -
else
echo "LJSpeech already downloaded"
fi