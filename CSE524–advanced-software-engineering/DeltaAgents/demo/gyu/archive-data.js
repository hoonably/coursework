// Case inputs derived from docs/demo-ko.html and reproduction/main/observations.tar.gz.
window.benchmarkCases = [
  {
    "title": "Coreutils-12",
    "commit": "7380cf792aa35b9328519c5f374036d5260704cb",
    "parent": "4dd208a3727a71aaf7d1e04465db3e9f7b301c3e",
    "test": "cut/049 --complement -c 1",
    "outcomes": {
      "parent_original": "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
      "parent_mutant": "80f1c888aeefc56e11d4d4f780f2be2dc21005059734cf08e870471a87f58073",
      "child_original": "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
      "child_mutant": "e325ddd86314d4e93243f1d9cd6a724ee3e93292407ff74e938e8bc921ab78e8"
    },
    "mutant": {
      "file": "src/cut.c",
      "original": "!=",
      "replacement": "=="
    }
  },
  {
    "title": "Commons CLI-37",
    "commit": "1bf9e6c551b6a2e7d37291673a1ff77c338ce131",
    "parent": "9e51962309fac2806f5fe0e4e3df94e0e187607a",
    "test": "org.apache.commons.cli.DefaultParserTest#testStopBursting",
    "outcomes": {
      "parent_original": "PASS",
      "parent_mutant": "PASS",
      "child_original": "PASS",
      "child_mutant": "FAIL"
    },
    "mutant": {
      "file": "src/main/java/org/apache/commons/cli/DefaultParser.java",
      "original": "&&",
      "replacement": "||"
    }
  },
  {
    "title": "Commons CSV-10",
    "commit": "1282503fb97d621b4225bd031757adbfada66181",
    "parent": "65f110ec14b9e7f202bb1a696c4c58560cfca48c",
    "test": "org.apache.commons.csv.CSVFormatTest#testFormat",
    "outcomes": {
      "parent_original": "PASS",
      "parent_mutant": "PASS",
      "child_original": "PASS",
      "child_mutant": "FAIL"
    },
    "mutant": {
      "file": "src/main/java/org/apache/commons/csv/CSVFormat.java",
      "original": "!=",
      "replacement": "=="
    }
  }
];
