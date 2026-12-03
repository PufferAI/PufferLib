// Checks puf_ini_load_env resolves config from PUFFER_ROOT / PUFFER_ENV_DIR,
// not the working directory, and the JSON line a log interval streams as.
// Driven by tests/test_build.sh, which writes the fixture inis and compiles
// this with the two defines pointing at them.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "ini.h"

int main(void) {
    Ini ini = {0};
    // myenv.ini lives in PUFFER_ENV_DIR (an out-of-tree env).
    puf_ini_load_env(&ini, "myenv", 0, NULL);
    assert(puf_ini_get(&ini, "env", "size") == 3);
    assert(puf_ini_get(&ini, "env", "only_in_default") == 7);
    puf_ini_free(&ini);

    // oceanenv.ini lives only in PUFFER_ROOT/config (an Ocean env).
    puf_ini_load_env(&ini, "oceanenv", 0, NULL);
    assert(puf_ini_get(&ini, "env", "size") == 2);
    puf_ini_free(&ini);

    // A log as one JSON line: in order, exact step counts, no NaN, strings escaped.
    Dict log = {0};
    dict_set(&log, "agent_steps", 12345678901.0);
    dict_set(&log, "losses/value", NAN);
    dict_set(&log, "env/score", 2.5);
    dict_set_str(&log, "load_model_path", "ck/\"a\\b\".bin");
    FILE* fp = tmpfile();
    puf_dict_write_json(fp, &log);
    char line[256] = {0};
    rewind(fp);
    assert(fgets(line, sizeof(line), fp));
    assert(strcmp(line, "{\"agent_steps\": 12345678901, \"env/score\": 2.5, "
        "\"load_model_path\": \"ck/\\\"a\\\\b\\\".bin\"}\n") == 0);
    fclose(fp);
    dict_clear(&log);
    printf("test_ini: ok\n");
    return 0;
}
