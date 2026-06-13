


    // !!! This file is generated using emlearn !!!

    #include <stdint.h>
    

static inline int32_t model_dt_tree_0(const int16_t *features, int32_t features_length) {
          if (features[52] < 0) {
              return 5;
          } else {
              if (features[389] < 0) {
                  if (features[559] < 0) {
                      if (features[57] < 0) {
                          if (features[54] < 0) {
                              if (features[403] < 0) {
                                  return 4;
                              } else {
                                  return 4;
                              }
                          } else {
                              if (features[169] < 0) {
                                  if (features[460] < 0) {
                                      return 3;
                                  } else {
                                      return 3;
                                  }
                              } else {
                                  return 4;
                              }
                          }
                      } else {
                          if (features[451] < 0) {
                              if (features[433] < 0) {
                                  if (features[49] < 0) {
                                      return 3;
                                  } else {
                                      if (features[199] < 0) {
                                          return 3;
                                      } else {
                                          return 4;
                                      }
                                  }
                              } else {
                                  if (features[50] < 0) {
                                      return 3;
                                  } else {
                                      return 3;
                                  }
                              }
                          } else {
                              if (features[461] < 0) {
                                  if (features[159] < 0) {
                                      if (features[557] < 0) {
                                          return 3;
                                      } else {
                                          return 3;
                                      }
                                  } else {
                                      if (features[55] < 0) {
                                          return 4;
                                      } else {
                                          return 3;
                                      }
                                  }
                              } else {
                                  if (features[50] < 0) {
                                      if (features[149] < 0) {
                                          return 3;
                                      } else {
                                          return 4;
                                      }
                                  } else {
                                      return 3;
                                  }
                              }
                          }
                      }
                  } else {
                      if (features[132] < 0) {
                          if (features[157] < 0) {
                              if (features[129] < 0) {
                                  return 3;
                              } else {
                                  if (features[101] < 0) {
                                      if (features[149] < 0) {
                                          return 4;
                                      } else {
                                          return 4;
                                      }
                                  } else {
                                      if (features[460] < 0) {
                                          return 3;
                                      } else {
                                          return 4;
                                      }
                                  }
                              }
                          } else {
                              return 3;
                          }
                      } else {
                          if (features[53] < 0) {
                              if (features[133] < 0) {
                                  return 3;
                              } else {
                                  return 4;
                              }
                          } else {
                              if (features[145] < 0) {
                                  return 4;
                              } else {
                                  return 3;
                              }
                          }
                      }
                  }
              } else {
                  if (features[201] < 0) {
                      if (features[74] < 0) {
                          if (features[448] < 0) {
                              if (features[275] < 0) {
                                  if (features[37] < 0) {
                                      if (features[49] < 0) {
                                          return 2;
                                      } else {
                                          return 2;
                                      }
                                  } else {
                                      return 0;
                                  }
                              } else {
                                  if (features[460] < 0) {
                                      if (features[42] < 0) {
                                          return 1;
                                      } else {
                                          return 1;
                                      }
                                  } else {
                                      return 1;
                                  }
                              }
                          } else {
                              if (features[222] < 0) {
                                  if (features[53] < 0) {
                                      if (features[101] < 0) {
                                          return 1;
                                      } else {
                                          return 0;
                                      }
                                  } else {
                                      if (features[490] < 0) {
                                          return 2;
                                      } else {
                                          return 2;
                                      }
                                  }
                              } else {
                                  if (features[37] < 0) {
                                      if (features[20] < 0) {
                                          return 2;
                                      } else {
                                          return 1;
                                      }
                                  } else {
                                      if (features[503] < 0) {
                                          return 0;
                                      } else {
                                          return 1;
                                      }
                                  }
                              }
                          }
                      } else {
                          if (features[52] < 0) {
                              if (features[57] < 0) {
                                  if (features[88] < 0) {
                                      return 2;
                                  } else {
                                      return 0;
                                  }
                              } else {
                                  if (features[117] < 0) {
                                      if (features[450] < 0) {
                                          return 1;
                                      } else {
                                          return 1;
                                      }
                                  } else {
                                      if (features[130] < 0) {
                                          return 1;
                                      } else {
                                          return 0;
                                      }
                                  }
                              }
                          } else {
                              if (features[222] < 0) {
                                  return 1;
                              } else {
                                  if (features[309] < 0) {
                                      return 0;
                                  } else {
                                      return 0;
                                  }
                              }
                          }
                      }
                  } else {
                      if (features[159] < 0) {
                          if (features[418] < 0) {
                              if (features[381] < 0) {
                                  return 1;
                              } else {
                                  return 2;
                              }
                          } else {
                              if (features[66] < 0) {
                                  return 0;
                              } else {
                                  if (features[89] < 0) {
                                      return 1;
                                  } else {
                                      if (features[412] < 0) {
                                          return 2;
                                      } else {
                                          return 2;
                                      }
                                  }
                              }
                          }
                      } else {
                          if (features[522] < 0) {
                              return 1;
                          } else {
                              return 1;
                          }
                      }
                  }
              }
          }
        }
        

int32_t model_dt_predict(const int16_t *features, int32_t features_length) {

        int32_t votes[6] = {0,};
        int32_t _class = -1;

        _class = model_dt_tree_0(features, features_length); votes[_class] += 1;
    
        int32_t most_voted_class = -1;
        int32_t most_voted_votes = 0;
        for (int32_t i=0; i<6; i++) {

            if (votes[i] > most_voted_votes) {
                most_voted_class = i;
                most_voted_votes = votes[i];
            }
        }
        return most_voted_class;
    }
    

int model_dt_predict_proba(const int16_t *features, int32_t features_length, float *out, int out_length) {

        int32_t _class = -1;

        for (int i=0; i<out_length; i++) {
            out[i] = 0.0f;
        }

        _class = model_dt_tree_0(features, features_length); out[_class] += 1.0f;
    
        // compute mean
        for (int i=0; i<out_length; i++) {
            out[i] = out[i] / 1;
        }
        return 0;
    }
    