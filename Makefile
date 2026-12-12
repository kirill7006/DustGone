.PHONY: build test app cli testgen clean

SWIFT := swift

build:
	$(SWIFT) build

test:
	$(SWIFT) test

cli:
	$(SWIFT) build --product dustgone

app:
	$(SWIFT) build --product DustGoneApp

testgen:
	$(SWIFT) build --product dustgone-testgen

clean:
	$(SWIFT) package clean
	rm -rf .build
