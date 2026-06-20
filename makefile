
.PHONY: generate plot clean

generate:
	python _warp/generate.py

plot:
	python _warp/plot.py

clean:
	rm -rf outputs/*