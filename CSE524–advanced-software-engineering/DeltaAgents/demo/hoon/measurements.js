// Saved Sol responses and native runs. No credentials or API requests.
const measurements = [
  {
    "mutants": {
      "m0": "2d700378374d5ee2",
      "m1": "15ee412c7972e3a4",
      "m2": "dd681c8a5162efea",
      "m3": "fb83b8839f34d7b8"
    },
    "parent_kill": {
      "m0": {
        "t0": true,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      },
      "m1": {
        "t0": true,
        "t1": true,
        "t2": true,
        "t3": true,
        "t4": true,
        "t5": true
      },
      "m2": {
        "t0": false,
        "t1": false,
        "t2": true,
        "t3": true,
        "t4": false,
        "t5": true
      },
      "m3": {
        "t0": false,
        "t1": true,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      }
    },
    "tests": {
      "t0": "cut/049 --complement -c 1",
      "t1": "cut/005 -c 2-",
      "t2": "cut/009 -c 1,3",
      "t3": "cut/017 -b 1",
      "t4": "cut/033 -f 1",
      "t5": "cut/001 -c 1"
    },
    "edits": {
      "m0": {
        "file": "src/cut.c",
        "method": "usage",
        "replace": "==",
        "source": "if (status [[[!=]]] EXIT_SUCCESS)"
      },
      "m1": {
        "file": "src/cut.c",
        "method": "main",
        "replace": "==",
        "source": "while ((optc = getopt_long (argc, argv, \"b:c:d:f:ns\", longopts, NULL)) [[[!=]]] -1)"
      },
      "m2": {
        "file": "src/cut.c",
        "method": "set_fields",
        "replace": "<",
        "source": "for (j = rp[i].lo; j [[[<=]]] rp[i].hi; j++)"
      },
      "m3": {
        "file": "src/cut.c",
        "method": "set_fields",
        "replace": "<=",
        "source": "for (i = 0; i [[[<]]] n_rp; i++)"
      }
    },
    "steps": [
      {
        "answer": {
          "ranking": [
            "m2",
            "m3",
            "m0",
            "m1"
          ]
        },
        "model": "gpt-6.2-sol",
        "seconds": 3.4856924153864384,
        "tier": "fast",
        "usage": {
          "input_tokens": 2853,
          "input_tokens_details": {
            "cache_write_tokens": 2850,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 2850
            },
            "cached_tokens": 0
          },
          "output_tokens": 23,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 2876
        }
      },
      {
        "answer": {
          "predict": {
            "m2": {
              "t3": true,
              "t5": true
            },
            "m3": {
              "t2": false,
              "t3": false
            }
          },
          "ranking": {
            "m2": [
              "t0",
              "t2",
              "t3",
              "t5",
              "t4",
              "t1"
            ],
            "m3": [
              "t0",
              "t1",
              "t2",
              "t3",
              "t5",
              "t4"
            ]
          }
        },
        "model": "gpt-6.2-sol",
        "seconds": 1.7049088403582573,
        "tier": "fast",
        "usage": {
          "input_tokens": 2574,
          "input_tokens_details": {
            "cache_write_tokens": 0,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 0
            },
            "cached_tokens": 2571
          },
          "output_tokens": 115,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 2689
        }
      },
      {
        "results": {
          "m2": {
            "t0": {
              "values": [
                "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
                "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb"
              ],
              "witness": true
            },
            "t2": {
              "values": [
                "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
                "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd",
                "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
                "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd"
              ],
              "witness": false
            }
          },
          "m3": {
            "t0": {
              "values": [
                "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
                "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399"
              ],
              "witness": false
            },
            "t1": {
              "values": [
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                null,
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                null
              ],
              "witness": false
            }
          }
        },
        "seconds": 0.7506237290799618,
        "setup": 0.3585226759314537
      },
      {
        "answer": {
          "mutants": "Prioritize m2: t0 is the only confirmed pair (current mutant aa770906 differs from current original 10a33235 and parent mutant c3e0acfc). m2/t2 differs from current original only. m3/t0 matches current original; m3/t1 lacks mutant outputs. m0 and m1 are untested.",
          "tests": "Retain t0 as the confirmed witness and t2 as a comparison. Rerun m3/t1 and capture both mutant outcomes, including exit status or timeout. Run untested pairs next, prioritizing t0 for m0 and m1."
        },
        "model": "gpt-6.2-sol",
        "seconds": 3.220843181014061,
        "tier": "fast",
        "usage": {
          "input_tokens": 3564,
          "input_tokens_details": {
            "cache_write_tokens": 3561,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 3561
            },
            "cached_tokens": 0
          },
          "output_tokens": 143,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 3707
        }
      },
      {
        "answer": {
          "ranking": [
            "m2",
            "m3",
            "m0",
            "m1"
          ]
        },
        "model": "gpt-6.2-sol",
        "seconds": 2.833308447152376,
        "tier": "fast",
        "usage": {
          "input_tokens": 2984,
          "input_tokens_details": {
            "cache_write_tokens": 2981,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 2981
            },
            "cached_tokens": 0
          },
          "output_tokens": 23,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 3007
        }
      },
      {
        "answer": {
          "predict": {
            "m2": {
              "t3": true,
              "t5": true
            },
            "m3": {
              "t2": false,
              "t3": false
            }
          },
          "ranking": {
            "m2": [
              "t0",
              "t2",
              "t3",
              "t5",
              "t4",
              "t1"
            ],
            "m3": [
              "t1",
              "t4",
              "t2",
              "t3",
              "t5",
              "t0"
            ]
          }
        },
        "model": "gpt-6.2-sol",
        "seconds": 1.6317714713513851,
        "tier": "fast",
        "usage": {
          "input_tokens": 2705,
          "input_tokens_details": {
            "cache_write_tokens": 2702,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 2702
            },
            "cached_tokens": 0
          },
          "output_tokens": 115,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 2820
        }
      },
      {
        "results": {
          "m2": {
            "t0": {
              "values": [
                "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
                "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb"
              ],
              "witness": true
            },
            "t2": {
              "values": [
                "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
                "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd",
                "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
                "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd"
              ],
              "witness": false
            }
          },
          "m3": {
            "t1": {
              "values": [
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                null,
                "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
                null
              ],
              "witness": false
            },
            "t4": {
              "values": [
                "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb",
                "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb",
                "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb",
                "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb"
              ],
              "witness": false
            }
          }
        },
        "seconds": 0.8558133393526077,
        "setup": 0.4335935637354851
      }
    ],
    "commit": "7380cf792aa35b9328519c5f374036d5260704cb"
  },
  {
    "mutants": {
      "m0": "9df5e3b8f38eb1f4",
      "m1": "61fb93cfb28c52cd",
      "m2": "ff289d6c204fa953",
      "m3": "5ed5d2518340544d"
    },
    "parent_kill": {
      "m0": {
        "t0": false,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": true
      },
      "m1": {
        "t0": false,
        "t1": true,
        "t2": false,
        "t3": false,
        "t4": true,
        "t5": false
      },
      "m2": {
        "t0": false,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      },
      "m3": {
        "t0": false,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      }
    },
    "tests": {
      "t0": "org.apache.commons.cli.DefaultParserTest#testMissingArg",
      "t1": "org.apache.commons.cli.DefaultParserTest#testSimpleLong",
      "t2": "org.apache.commons.cli.DefaultParserTest#testDoubleDash1",
      "t3": "org.apache.commons.cli.DefaultParserTest#testStopBursting",
      "t4": "org.apache.commons.cli.DefaultParserTest#testSimpleShort",
      "t5": "org.apache.commons.cli.DefaultParserTest#testNegativeArgument"
    },
    "edits": {
      "m0": {
        "file": "src/main/java/org/apache/commons/cli/DefaultParser.java",
        "method": "isLongOption",
        "replace": "!=",
        "source": "String t = pos [[[==]]] -1 ? token : token.substring(0, pos);"
      },
      "m1": {
        "file": "src/main/java/org/apache/commons/cli/DefaultParser.java",
        "method": "handleToken",
        "replace": "||",
        "source": "else if (currentOption != null && currentOption.acceptsArg() [[[&&]]] isArgument(token))"
      },
      "m2": {
        "file": "src/main/java/org/apache/commons/cli/DefaultParser.java",
        "method": "isOption",
        "replace": "&&",
        "source": "return isLongOption(token) [[[||]]] isShortOption(token);"
      },
      "m3": {
        "file": "src/main/java/org/apache/commons/cli/DefaultParser.java",
        "method": "isLongOption",
        "replace": "&&",
        "source": "if (!token.startsWith(\"-\") [[[||]]] token.length() == 1)"
      }
    },
    "steps": [
      {
        "answer": {
          "ranking": [
            "m2",
            "m1",
            "m0",
            "m3"
          ]
        },
        "model": "gpt-6.2-sol",
        "seconds": 4.378414012491703,
        "tier": "fast",
        "usage": {
          "input_tokens": 1219,
          "input_tokens_details": {
            "cache_write_tokens": 1216,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1216
            },
            "cached_tokens": 0
          },
          "output_tokens": 100,
          "output_tokens_details": {
            "reasoning_tokens": 75
          },
          "total_tokens": 1319
        }
      },
      {
        "answer": {
          "predict": {
            "m1": {
              "t1": true,
              "t4": true
            },
            "m2": {
              "t2": false,
              "t5": false
            }
          },
          "ranking": {
            "m1": [
              "t3",
              "t0",
              "t1",
              "t4",
              "t2",
              "t5"
            ],
            "m2": [
              "t3",
              "t0",
              "t5",
              "t2",
              "t4",
              "t1"
            ]
          }
        },
        "model": "gpt-6.2-sol",
        "seconds": 3.516728177666664,
        "tier": "fast",
        "usage": {
          "input_tokens": 957,
          "input_tokens_details": {
            "cache_write_tokens": 0,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 0
            },
            "cached_tokens": 0
          },
          "output_tokens": 209,
          "output_tokens_details": {
            "reasoning_tokens": 92
          },
          "total_tokens": 1166
        }
      },
      {
        "results": {
          "m1": {
            "t0": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            },
            "t3": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "FAIL"
              ],
              "witness": true
            }
          },
          "m2": {
            "t0": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            },
            "t3": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            }
          }
        },
        "seconds": 16.245147433131933,
        "setup": 14.862942945212126
      },
      {
        "answer": {
          "mutants": "Keep m1/t3 as the sole confirmed witness: PASS/PASS/PASS/FAIL. Prioritize m0 and m3, which have no executed evidence. m2 showed no divergence on t0 or t3; retain those results without generalizing.",
          "tests": "Keep t3 (testStopBursting) as a regression witness and retain t0’s all-PASS results for m1/m2. Run t1, t2, t4, and t5 across all mutants, plus t0 and t3 for m0/m3. Capture all four outputs per pair and require both inequalities."
        },
        "model": "gpt-6.2-sol",
        "seconds": 2.9452216289937496,
        "tier": "fast",
        "usage": {
          "input_tokens": 1472,
          "input_tokens_details": {
            "cache_write_tokens": 1469,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1469
            },
            "cached_tokens": 0
          },
          "output_tokens": 134,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 1606
        }
      },
      {
        "answer": {
          "ranking": [
            "m1",
            "m2",
            "m0",
            "m3"
          ]
        },
        "model": "gpt-6.2-sol",
        "seconds": 2.430472306907177,
        "tier": "fast",
        "usage": {
          "input_tokens": 1350,
          "input_tokens_details": {
            "cache_write_tokens": 1347,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1347
            },
            "cached_tokens": 0
          },
          "output_tokens": 96,
          "output_tokens_details": {
            "reasoning_tokens": 71
          },
          "total_tokens": 1446
        }
      },
      {
        "answer": {
          "predict": {
            "m1": {
              "t1": true,
              "t4": true
            },
            "m2": {
              "t2": false,
              "t5": false
            }
          },
          "ranking": {
            "m1": [
              "t3",
              "t2",
              "t1",
              "t4",
              "t5",
              "t0"
            ],
            "m2": [
              "t1",
              "t4",
              "t2",
              "t5",
              "t3",
              "t0"
            ]
          }
        },
        "model": "gpt-6.2-sol",
        "seconds": 1.6403087116777897,
        "tier": "fast",
        "usage": {
          "input_tokens": 1087,
          "input_tokens_details": {
            "cache_write_tokens": 1084,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1084
            },
            "cached_tokens": 0
          },
          "output_tokens": 115,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 1202
        }
      },
      {
        "results": {
          "m1": {
            "t2": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            },
            "t3": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "FAIL"
              ],
              "witness": true
            }
          },
          "m2": {
            "t1": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            },
            "t4": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            }
          }
        },
        "seconds": 16.630535695701838,
        "setup": 15.19279445707798
      }
    ],
    "commit": "1bf9e6c551b6a2e7d37291673a1ff77c338ce131"
  },
  {
    "mutants": {
      "m0": "e33515df9a7b0a31",
      "m1": "c70ee57d4a600dfa",
      "m2": "288fce7f7a569b2a",
      "m3": "7ea0dc2a27ed6b9e"
    },
    "parent_kill": {
      "m0": {
        "t0": true,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      },
      "m1": {
        "t0": false,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      },
      "m2": {
        "t0": false,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      },
      "m3": {
        "t0": false,
        "t1": false,
        "t2": false,
        "t3": false,
        "t4": false,
        "t5": false
      }
    },
    "tests": {
      "t0": "org.apache.commons.csv.CSVFormatTest#testFormat",
      "t1": "org.apache.commons.csv.CSVFormatTest#testWithQuoteChar",
      "t2": "org.apache.commons.csv.CSVFormatTest#testEquals",
      "t3": "org.apache.commons.csv.CSVFormatTest#testEqualsHeader",
      "t4": "org.apache.commons.csv.CSVFormatTest#testWithIgnoreEmptyLines",
      "t5": "org.apache.commons.csv.CSVFormatTest#testWithDelimiter"
    },
    "edits": {
      "m0": {
        "file": "src/main/java/org/apache/commons/csv/CSVFormat.java",
        "method": "isQuoting",
        "replace": "==",
        "source": "return quoteChar [[[!=]]] null;"
      },
      "m1": {
        "file": "src/main/java/org/apache/commons/csv/CSVFormat.java",
        "method": "getHeader",
        "replace": "==",
        "source": "return header [[[!=]]] null ? header.clone() : null;"
      },
      "m2": {
        "file": "src/main/java/org/apache/commons/csv/CSVFormat.java",
        "method": "toString",
        "replace": "==",
        "source": "if (header [[[!=]]] null) {"
      },
      "m3": {
        "file": "src/main/java/org/apache/commons/csv/CSVFormat.java",
        "method": "toString",
        "replace": "==",
        "source": "if(recordSeparator [[[!=]]] null) {"
      }
    },
    "steps": [
      {
        "answer": {
          "ranking": [
            "m1",
            "m0",
            "m2",
            "m3"
          ]
        },
        "model": "gpt-6.2-sol",
        "seconds": 3.593175210058689,
        "tier": "fast",
        "usage": {
          "input_tokens": 1680,
          "input_tokens_details": {
            "cache_write_tokens": 1677,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1677
            },
            "cached_tokens": 0
          },
          "output_tokens": 23,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 1703
        }
      },
      {
        "answer": {
          "predict": {
            "m0": {
              "t2": false,
              "t5": false
            },
            "m1": {
              "t1": false,
              "t2": false
            }
          },
          "ranking": {
            "m0": [
              "t0",
              "t1",
              "t5",
              "t2",
              "t3",
              "t4"
            ],
            "m1": [
              "t0",
              "t3",
              "t2",
              "t1",
              "t5",
              "t4"
            ]
          }
        },
        "model": "gpt-6.2-sol",
        "seconds": 3.3366194739937782,
        "tier": "fast",
        "usage": {
          "input_tokens": 1394,
          "input_tokens_details": {
            "cache_write_tokens": 1391,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1391
            },
            "cached_tokens": 0
          },
          "output_tokens": 115,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 1509
        }
      },
      {
        "results": {
          "m0": {
            "t0": {
              "values": [
                "PASS",
                "FAIL",
                "PASS",
                "FAIL"
              ],
              "witness": false
            },
            "t1": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            }
          },
          "m1": {
            "t0": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "FAIL"
              ],
              "witness": true
            },
            "t3": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            }
          }
        },
        "seconds": 9.704191539436579,
        "setup": 8.124751135706902
      },
      {
        "answer": {
          "mutants": "Prioritize m1 (getHeader): m1/t0 is the only observed qualifying pair (PASS/PASS/PASS/FAIL). Retain m0/t0 as a non-witness (PASS/FAIL/PASS/FAIL). No executed evidence for m2 or m3.",
          "tests": "Rerun t0 (testFormat) against m1 on both revisions and retain all four outputs. Keep m1/t3 and m0/t1 as all-PASS non-witnesses. Treat unexecuted pairs as unknown."
        },
        "model": "gpt-6.2-sol",
        "seconds": 1.9636629149317741,
        "tier": "fast",
        "usage": {
          "input_tokens": 1938,
          "input_tokens_details": {
            "cache_write_tokens": 1935,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1935
            },
            "cached_tokens": 0
          },
          "output_tokens": 125,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 2063
        }
      },
      {
        "answer": {
          "ranking": [
            "m1",
            "m0",
            "m2",
            "m3"
          ]
        },
        "model": "gpt-6.2-sol",
        "seconds": 2.7553787752985954,
        "tier": "fast",
        "usage": {
          "input_tokens": 1793,
          "input_tokens_details": {
            "cache_write_tokens": 1790,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1790
            },
            "cached_tokens": 0
          },
          "output_tokens": 23,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 1816
        }
      },
      {
        "answer": {
          "predict": {
            "m0": {
              "t2": false,
              "t5": false
            },
            "m1": {
              "t1": false,
              "t5": false
            }
          },
          "ranking": {
            "m0": [
              "t0",
              "t1",
              "t5",
              "t2",
              "t3",
              "t4"
            ],
            "m1": [
              "t0",
              "t3",
              "t1",
              "t5",
              "t2",
              "t4"
            ]
          }
        },
        "model": "gpt-6.2-sol",
        "seconds": 1.7803460359573364,
        "tier": "fast",
        "usage": {
          "input_tokens": 1507,
          "input_tokens_details": {
            "cache_write_tokens": 1504,
            "cache_write_tokens_details": {
              "ttl_12h_tokens": 0,
              "ttl_30m_tokens": 1504
            },
            "cached_tokens": 0
          },
          "output_tokens": 115,
          "output_tokens_details": {
            "reasoning_tokens": 0
          },
          "total_tokens": 1622
        }
      },
      {
        "results": {
          "m0": {
            "t0": {
              "values": [
                "PASS",
                "FAIL",
                "PASS",
                "FAIL"
              ],
              "witness": false
            },
            "t1": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            }
          },
          "m1": {
            "t0": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "FAIL"
              ],
              "witness": true
            },
            "t3": {
              "values": [
                "PASS",
                "PASS",
                "PASS",
                "PASS"
              ],
              "witness": false
            }
          }
        },
        "seconds": 9.244192723184824,
        "setup": 7.7768061980605125
      }
    ],
    "commit": "1282503fb97d621b4225bd031757adbfada66181"
  }
];
// Full-method runs with feedback restricted to selected mutants.
const verifiedRuns = [
  [
    {
      "answer": {
        "ranking": [
          "m2",
          "m3",
          "m0",
          "m1"
        ]
      },
      "model": "gpt-6.2-sol",
      "seconds": 3.9629958532750607,
      "tier": "fast",
      "usage": {
        "input_tokens": 7321,
        "input_tokens_details": {
          "cache_write_tokens": 7318,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 7318
          },
          "cached_tokens": 0
        },
        "output_tokens": 23,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 7344
      }
    },
    {
      "answer": {
        "predict": {
          "m2": {
            "rank3": true,
            "rank4": true
          },
          "m3": {
            "rank3": false,
            "rank4": false
          }
        },
        "ranking": {
          "m2": [
            "t0",
            "t2",
            "t3",
            "t5",
            "t4",
            "t1"
          ],
          "m3": [
            "t1",
            "t0",
            "t2",
            "t3",
            "t5",
            "t4"
          ]
        }
      },
      "model": "gpt-6.2-sol",
      "seconds": 1.695343755185604,
      "tier": "fast",
      "usage": {
        "input_tokens": 5965,
        "input_tokens_details": {
          "cache_write_tokens": 5962,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 5962
          },
          "cached_tokens": 0
        },
        "output_tokens": 116,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 6081
      }
    },
    {
      "results": {
        "m2": {
          "t0": {
            "values": [
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb"
            ],
            "witness": true
          },
          "t2": {
            "values": [
              "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
              "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd",
              "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
              "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd"
            ],
            "witness": false
          }
        },
        "m3": {
          "t0": {
            "values": [
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399"
            ],
            "witness": false
          },
          "t1": {
            "values": [
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              null,
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              null
            ],
            "witness": false
          }
        }
      },
      "seconds": 0.9143247492611408,
      "setup": 0.43344947695732117
    },
    {
      "answer": {
        "mutants": "Keep m2: t0 is a witness; t2 changes output identically across revisions. Deprioritize m3: t0 matches current original, and both mutant results are null on t1. For another candidate, target the shared endpoint loop that now feeds delimiter bookkeeping.",
        "tests": "Keep t0 as the confirmed witness and t2 as a regression control. Next try `cut -b 1-2,2-3 --output-delimiter=:` on `abcd\\n` to probe whether dropping an endpoint changes delimiter placement across revisions. Compare all four outputs before calling it a witness."
      },
      "model": "gpt-6.2-sol",
      "seconds": 2.7810922749340534,
      "tier": "fast",
      "usage": {
        "input_tokens": 6250,
        "input_tokens_details": {
          "cache_write_tokens": 6247,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 6247
          },
          "cached_tokens": 0
        },
        "output_tokens": 139,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 6389
      }
    },
    {
      "answer": {
        "ranking": [
          "m2",
          "m0",
          "m3",
          "m1"
        ]
      },
      "model": "gpt-6.2-sol",
      "seconds": 1.050838977098465,
      "tier": "fast",
      "usage": {
        "input_tokens": 7377,
        "input_tokens_details": {
          "cache_write_tokens": 7374,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 7374
          },
          "cached_tokens": 0
        },
        "output_tokens": 23,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 7400
      }
    },
    {
      "answer": {
        "predict": {
          "m0": {
            "rank3": false,
            "rank4": false
          },
          "m2": {
            "rank3": true,
            "rank4": true
          }
        },
        "ranking": {
          "m0": [
            "t0",
            "t1",
            "t2",
            "t3",
            "t4",
            "t5"
          ],
          "m2": [
            "t0",
            "t2",
            "t3",
            "t5",
            "t4",
            "t1"
          ]
        }
      },
      "model": "gpt-6.2-sol",
      "seconds": 1.7965611219406128,
      "tier": "fast",
      "usage": {
        "input_tokens": 4919,
        "input_tokens_details": {
          "cache_write_tokens": 4916,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 4916
          },
          "cached_tokens": 0
        },
        "output_tokens": 116,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 5035
      }
    },
    {
      "results": {
        "m0": {
          "t0": {
            "values": [
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "3b220e9aab4f2cca058b5cedd886668782f94680daac2bf8ecdc43cdce185fd1",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399"
            ],
            "witness": false
          },
          "t1": {
            "values": [
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399"
            ],
            "witness": false
          }
        },
        "m2": {
          "t0": {
            "values": [
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "c3e0acfc7572b1422d792e8fa566e13bda020a2020ab576ae438872e7cfe548c",
              "10a332355b9c020c67c3ae545a5d181a023c2b48415ae9273360341e2df25399",
              "aa770906bba13296d97ac72c31947b53b5094c7cdea694256edfa3b8f97d0dbb"
            ],
            "witness": true
          },
          "t2": {
            "values": [
              "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
              "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd",
              "021b5842a8d706cf60e53c464edcc5f42cebb56585977e39b2318b9f0086173f",
              "838e60e2a6daf67ce2def4f8b493cfeee797a4157f8072901314346474e182bd"
            ],
            "witness": false
          }
        }
      },
      "seconds": 0.7810253985226154,
      "setup": 0.4453301429748535
    }
  ],
  [
    {
      "answer": {
        "ranking": [
          "m2",
          "m0",
          "m1",
          "m3"
        ]
      },
      "model": "gpt-6.2-sol",
      "seconds": 2.822183284908533,
      "tier": "fast",
      "usage": {
        "input_tokens": 1065,
        "input_tokens_details": {
          "cache_write_tokens": 1062,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1062
          },
          "cached_tokens": 0
        },
        "output_tokens": 69,
        "output_tokens_details": {
          "reasoning_tokens": 44
        },
        "total_tokens": 1134
      }
    },
    {
      "answer": {
        "predict": {
          "m0": {
            "rank3": false,
            "rank4": false
          },
          "m2": {
            "rank3": false,
            "rank4": false
          }
        },
        "ranking": {
          "m0": [
            "t5",
            "t3",
            "t1",
            "t4",
            "t2",
            "t0"
          ],
          "m2": [
            "t3",
            "t5",
            "t1",
            "t4",
            "t2",
            "t0"
          ]
        }
      },
      "model": "gpt-6.2-sol",
      "seconds": 3.2252394519746304,
      "tier": "fast",
      "usage": {
        "input_tokens": 1783,
        "input_tokens_details": {
          "cache_write_tokens": 1780,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1780
          },
          "cached_tokens": 0
        },
        "output_tokens": 154,
        "output_tokens_details": {
          "reasoning_tokens": 36
        },
        "total_tokens": 1937
      }
    },
    {
      "results": {
        "m0": {
          "t3": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          },
          "t5": {
            "values": [
              "PASS",
              "FAIL",
              "PASS",
              "FAIL"
            ],
            "witness": false
          }
        },
        "m2": {
          "t3": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          },
          "t5": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        }
      },
      "seconds": 16.524670984596014,
      "setup": 15.113651312887669
    },
    {
      "answer": {
        "mutants": "Neither mutant yielded a witness. Both passed t3 in all four runs; m2 also passed all four on t5. On t5, m0 failed on both revisions while both originals passed. Prioritize m2; use m0/t5 as a control.",
        "tests": "Extend t5’s pending-argument setup: register short option a and a long option with prefix xy, but no short xy; try ['-b','-xy'], registering short x too. This probes the changed short lookup under m2. Compare parsed values and exception details across all four runs."
      },
      "model": "gpt-6.2-sol",
      "seconds": 2.741426259279251,
      "tier": "fast",
      "usage": {
        "input_tokens": 1589,
        "input_tokens_details": {
          "cache_write_tokens": 1586,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1586
          },
          "cached_tokens": 0
        },
        "output_tokens": 134,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1723
      }
    },
    {
      "answer": {
        "ranking": [
          "m2",
          "m3",
          "m0",
          "m1"
        ]
      },
      "model": "gpt-6.2-sol",
      "seconds": 0.9377475641667843,
      "tier": "fast",
      "usage": {
        "input_tokens": 1119,
        "input_tokens_details": {
          "cache_write_tokens": 1116,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1116
          },
          "cached_tokens": 0
        },
        "output_tokens": 23,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1142
      }
    },
    {
      "answer": {
        "predict": {
          "m2": {
            "rank3": false,
            "rank4": false
          },
          "m3": {
            "rank3": false,
            "rank4": false
          }
        },
        "ranking": {
          "m2": [
            "t5",
            "t4",
            "t1",
            "t3",
            "t2",
            "t0"
          ],
          "m3": [
            "t4",
            "t1",
            "t5",
            "t3",
            "t2",
            "t0"
          ]
        }
      },
      "model": "gpt-6.2-sol",
      "seconds": 3.9732812345027924,
      "tier": "fast",
      "usage": {
        "input_tokens": 1847,
        "input_tokens_details": {
          "cache_write_tokens": 1844,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1844
          },
          "cached_tokens": 0
        },
        "output_tokens": 116,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1963
      }
    },
    {
      "results": {
        "m2": {
          "t4": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          },
          "t5": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        },
        "m3": {
          "t1": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          },
          "t4": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        }
      },
      "seconds": 15.931431148201227,
      "setup": 14.610697716474533
    }
  ],
  [
    {
      "answer": {
        "ranking": [
          "m1",
          "m0",
          "m2",
          "m3"
        ]
      },
      "model": "gpt-6.2-sol",
      "seconds": 1.1858653724193573,
      "tier": "fast",
      "usage": {
        "input_tokens": 1591,
        "input_tokens_details": {
          "cache_write_tokens": 1588,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1588
          },
          "cached_tokens": 0
        },
        "output_tokens": 23,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1614
      }
    },
    {
      "answer": {
        "predict": {
          "m0": {
            "rank3": false,
            "rank4": false
          },
          "m1": {
            "rank3": false,
            "rank4": false
          }
        },
        "ranking": {
          "m0": [
            "t0",
            "t3",
            "t2",
            "t1",
            "t4",
            "t5"
          ],
          "m1": [
            "t0",
            "t3",
            "t2",
            "t1",
            "t4",
            "t5"
          ]
        }
      },
      "model": "gpt-6.2-sol",
      "seconds": 1.6772858910262585,
      "tier": "fast",
      "usage": {
        "input_tokens": 1720,
        "input_tokens_details": {
          "cache_write_tokens": 1717,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1717
          },
          "cached_tokens": 0
        },
        "output_tokens": 116,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1836
      }
    },
    {
      "results": {
        "m0": {
          "t0": {
            "values": [
              "PASS",
              "FAIL",
              "PASS",
              "FAIL"
            ],
            "witness": false
          },
          "t3": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        },
        "m1": {
          "t0": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "FAIL"
            ],
            "witness": true
          },
          "t3": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        }
      },
      "seconds": 9.423547133803368,
      "setup": 7.900662437081337
    },
    {
      "answer": {
        "mutants": "Keep m1: t0 is a witness (PASS/PASS/PASS/FAIL). m0 fails t0 on both revisions, so it is not a witness. Both mutants pass t3 in all four runs. For m0, target the new constructor header-printing path.",
        "tests": "Retain t0 for m1. For m0, adapt t3’s header setup to construct a printer with a quoted format and a header field containing the delimiter. Capture constructor output before writing any data, then compare all four runs."
      },
      "model": "gpt-6.2-sol",
      "seconds": 3.212124291807413,
      "tier": "fast",
      "usage": {
        "input_tokens": 1526,
        "input_tokens_details": {
          "cache_write_tokens": 1523,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1523
          },
          "cached_tokens": 0
        },
        "output_tokens": 125,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1651
      }
    },
    {
      "answer": {
        "ranking": [
          "m1",
          "m0",
          "m2",
          "m3"
        ]
      },
      "model": "gpt-6.2-sol",
      "seconds": 0.912427619099617,
      "tier": "fast",
      "usage": {
        "input_tokens": 1648,
        "input_tokens_details": {
          "cache_write_tokens": 1645,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1645
          },
          "cached_tokens": 0
        },
        "output_tokens": 23,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1671
      }
    },
    {
      "answer": {
        "predict": {
          "m0": {
            "rank3": false,
            "rank4": false
          },
          "m1": {
            "rank3": false,
            "rank4": false
          }
        },
        "ranking": {
          "m0": [
            "t0",
            "t3",
            "t1",
            "t5",
            "t2",
            "t4"
          ],
          "m1": [
            "t0",
            "t3",
            "t2",
            "t1",
            "t5",
            "t4"
          ]
        }
      },
      "model": "gpt-6.2-sol",
      "seconds": 1.799451109021902,
      "tier": "fast",
      "usage": {
        "input_tokens": 1771,
        "input_tokens_details": {
          "cache_write_tokens": 1768,
          "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 1768
          },
          "cached_tokens": 0
        },
        "output_tokens": 116,
        "output_tokens_details": {
          "reasoning_tokens": 0
        },
        "total_tokens": 1887
      }
    },
    {
      "results": {
        "m0": {
          "t0": {
            "values": [
              "PASS",
              "FAIL",
              "PASS",
              "FAIL"
            ],
            "witness": false
          },
          "t3": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        },
        "m1": {
          "t0": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "FAIL"
            ],
            "witness": true
          },
          "t3": {
            "values": [
              "PASS",
              "PASS",
              "PASS",
              "PASS"
            ],
            "witness": false
          }
        }
      },
      "seconds": 9.422557927668095,
      "setup": 7.930491704493761
    }
  ]
];
// Coreutils-21 replay · recorded native outcomes and API responses.
measurements.push({
  "mutants": {
    "m0": "edc586bbe2035d92",
    "m1": "1af668d97c972014",
    "m2": "b8bdedba86028cc6",
    "m3": "be47a5802603e2c2"
  },
  "parent_kill": {
    "m0": {
      "t0": true,
      "t1": true,
      "t2": false,
      "t3": true,
      "t4": false,
      "t5": true
    },
    "m1": {
      "t0": false,
      "t1": false,
      "t2": false,
      "t3": false,
      "t4": false,
      "t5": false
    },
    "m2": {
      "t0": false,
      "t1": false,
      "t2": false,
      "t3": false,
      "t4": false,
      "t5": false
    },
    "m3": {
      "t0": true,
      "t1": true,
      "t2": true,
      "t3": true,
      "t4": true,
      "t5": true
    }
  },
  "tests": {
    "t0": "cut/097 -d : -f 2-3",
    "t1": "cut/092 --complement -f 2-4,3-5",
    "t2": "cut/102 -s -d : -f 1 --output-delimiter=+",
    "t3": "cut/047 -f 2-4,3-5",
    "t4": "cut/049 --complement -c 1",
    "t5": "cut/012 -c 2-4,3-5"
  },
  "commit": "ae5717158f1b9f31b986b0f4416582684039ec55",
  "parent": "607614ae962f0e76ccaf2df132eff3e4864f75cc",
  "edits": {
    "m0": {
      "file": "src/cut.c",
      "method": "set_fields",
      "replace": "==",
      "source": "if (eol_range_start [[[!=]]] 0)"
    },
    "m1": {
      "file": "src/cut.c",
      "method": "set_fields",
      "replace": "<=",
      "source": "if (value [[[<]]] initial)"
    },
    "m2": {
      "file": "src/cut.c",
      "method": "set_fields",
      "replace": "&&",
      "source": "if (!in_digits [[[||]]] !num_start)"
    },
    "m3": {
      "file": "src/cut.c",
      "method": "set_fields",
      "replace": "!=",
      "source": "else if (*fieldstr == ',' || isblank (*fieldstr) || *fieldstr [[[==]]] '\\0')"
    }
  },
  "stdin": {
    "t0": "abc\ndef\n",
    "t1": "a:b::d\nx:y:z\nlast",
    "t2": "",
    "t3": "r\ts\tt\n1\t2\t3\n",
    "t4": "abc\ndef\n",
    "t5": "a:b::d\nx:y:z\nlast"
  }
});
verifiedRuns.push([
  {
    "answer": {
      "ranking": [
        "m1",
        "m0",
        "m3",
        "m2"
      ]
    },
    "model": "gpt-6.2-sol",
    "seconds": 0.9041138403117657,
    "tier": "fast",
    "usage": {
      "input_tokens": 8371,
      "input_tokens_details": {
        "cache_write_tokens": 8368,
        "cache_write_tokens_details": {
          "ttl_12h_tokens": 0,
          "ttl_30m_tokens": 8368
        },
        "cached_tokens": 0
      },
      "output_tokens": 23,
      "output_tokens_details": {
        "reasoning_tokens": 0
      },
      "total_tokens": 8394
    }
  },
  {
    "answer": {
      "predict": {
        "m0": {
          "rank3": true,
          "rank4": true
        },
        "m1": {
          "rank3": false,
          "rank4": false
        }
      },
      "ranking": {
        "m0": [
          "t5",
          "t3",
          "t1",
          "t0",
          "t4",
          "t2"
        ],
        "m1": [
          "t5",
          "t3",
          "t1",
          "t0",
          "t4",
          "t2"
        ]
      }
    },
    "model": "gpt-6.2-sol",
    "seconds": 1.7864864319562912,
    "tier": "fast",
    "usage": {
      "input_tokens": 5222,
      "input_tokens_details": {
        "cache_write_tokens": 5219,
        "cache_write_tokens_details": {
          "ttl_12h_tokens": 0,
          "ttl_30m_tokens": 5219
        },
        "cached_tokens": 0
      },
      "output_tokens": 116,
      "output_tokens_details": {
        "reasoning_tokens": 0
      },
      "total_tokens": 5338
    }
  },
  {
    "results": {
      "m0": {
        "t3": {
          "values": [
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "3978a186a5d4d3d1710debe26da759521fd6cf97a16e3c97c3cb7b7758e2bb30",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "3978a186a5d4d3d1710debe26da759521fd6cf97a16e3c97c3cb7b7758e2bb30"
          ],
          "witness": false
        },
        "t5": {
          "values": [
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "c4098ae13994e4c297e769f13fb2f286150ac7efa36711dd18d04108aa16067e",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "c4098ae13994e4c297e769f13fb2f286150ac7efa36711dd18d04108aa16067e"
          ],
          "witness": false
        }
      },
      "m1": {
        "t3": {
          "values": [
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33"
          ],
          "witness": false
        },
        "t5": {
          "values": [
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c"
          ],
          "witness": false
        }
      }
    },
    "seconds": 1.1519852094352245,
    "setup": 0.7446225993335247
  },
  {
    "answer": {
      "mutants": "On t3/t5, m0 differs from both originals but matches its parent mutant; m1 leaves all four outputs equal. Retain m0 as a control. Prioritize m1 at the revised decreasing-range diagnostic, where equal endpoints can exercise the revision-specific error text.",
      "tests": "Adapt t3/t5 to equal-endpoint ranges (2-2, -1), with 3-2 as a diagnostic control. Probe 1-0 and 0-0 for changed endpoint handling. Capture exit status, stdout, and stderr for all four executions; require current mutant to differ from current original and parent mutant."
    },
    "model": "gpt-6.2-sol",
    "seconds": 4.338675741106272,
    "tier": "fast",
    "usage": {
      "input_tokens": 5596,
      "input_tokens_details": {
        "cache_write_tokens": 5593,
        "cache_write_tokens_details": {
          "ttl_12h_tokens": 0,
          "ttl_30m_tokens": 5593
        },
        "cached_tokens": 0
      },
      "output_tokens": 138,
      "output_tokens_details": {
        "reasoning_tokens": 0
      },
      "total_tokens": 5734
    }
  },
  {
    "answer": {
      "ranking": [
        "m1",
        "m3",
        "m0",
        "m2"
      ]
    },
    "model": "gpt-6.2-sol",
    "seconds": 2.4205329939723015,
    "tier": "fast",
    "usage": {
      "input_tokens": 8427,
      "input_tokens_details": {
        "cache_write_tokens": 8424,
        "cache_write_tokens_details": {
          "ttl_12h_tokens": 0,
          "ttl_30m_tokens": 8424
        },
        "cached_tokens": 0
      },
      "output_tokens": 165,
      "output_tokens_details": {
        "reasoning_tokens": 140
      },
      "total_tokens": 8592
    }
  },
  {
    "answer": {
      "predict": {
        "m1": {
          "rank3": false,
          "rank4": false
        },
        "m3": {
          "rank3": true,
          "rank4": true
        }
      },
      "ranking": {
        "m1": [
          "t3",
          "t5",
          "t1",
          "t0",
          "t4",
          "t2"
        ],
        "m3": [
          "t3",
          "t5",
          "t1",
          "t0",
          "t4",
          "t2"
        ]
      }
    },
    "model": "gpt-6.2-sol",
    "seconds": 1.720095455646515,
    "tier": "fast",
    "usage": {
      "input_tokens": 5289,
      "input_tokens_details": {
        "cache_write_tokens": 5286,
        "cache_write_tokens_details": {
          "ttl_12h_tokens": 0,
          "ttl_30m_tokens": 5286
        },
        "cached_tokens": 0
      },
      "output_tokens": 116,
      "output_tokens_details": {
        "reasoning_tokens": 0
      },
      "total_tokens": 5405
    }
  },
  {
    "results": {
      "m1": {
        "t3": {
          "values": [
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33"
          ],
          "witness": false
        },
        "t5": {
          "values": [
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c"
          ],
          "witness": false
        }
      },
      "m3": {
        "t3": {
          "values": [
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "25a95f4ca77a39cc5ee1d85c21e3651a21cade3d6405b3277552d1efb67f5551",
            "cf7745402a01522fad25b01d22a65785c2c2567daf620dabe2d9ce5eb0ff1e33",
            "43993b3f7a83c461a14178ea389f09e136bf6ae00ca648a9b3564cec7202f994"
          ],
          "witness": true
        },
        "t5": {
          "values": [
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "25a95f4ca77a39cc5ee1d85c21e3651a21cade3d6405b3277552d1efb67f5551",
            "6aa1a4a48840ca171672b55389b4f21da013c10f71990b1169f11ff1c072ae7c",
            "43993b3f7a83c461a14178ea389f09e136bf6ae00ca648a9b3564cec7202f994"
          ],
          "witness": true
        }
      }
    },
    "seconds": 1.058717779815197,
    "setup": 0.6630573011934757
  }
]);
