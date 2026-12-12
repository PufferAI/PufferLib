#include "box2d/box2d.h"
#include "raylib.h"
typedef float obs_t;
#include "pufferenv.h"

#define NUM_ATNS 4
#define ACT_SIZES {2, 2, 2, 2}
#define OBS_SIZE 27

#define FINISH_DISTANCE 100.0f
#define MIN_DISTANCE -3.0f
#define MAX_STEPS 3600

// Metres, with positive y pointing down.
enum {
    TORSO, LEFT_THIGH, LEFT_SHIN, LEFT_FOOT, LEFT_ARM, LEFT_FOREARM,
    RIGHT_THIGH, RIGHT_SHIN, RIGHT_FOOT, RIGHT_ARM, RIGHT_FOREARM, HEAD, BODY_COUNT
};

typedef struct {
    int parent;
    float start, end, angle, lo, hi, density, radius, brake;
    bool falls;
} Part;

Part parts[BODY_COUNT] = {
    // parent      start  end    angle   lo     hi    dens  rad    brake  falls
    {-1,            0,   -.55f,  .036f,  0,     0,    40,  .080f,  0,     true }, // TORSO
    {TORSO,         0,    .46f, -.20f, -1.3f,  1.3f,  25,  .026f,  1.0f,  false}, // LEFT_THIGH
    {LEFT_THIGH,    0,    .45f,  .08f,  0.0f,  2.3f,  25,  .026f,  1.0f,  false}, // LEFT_SHIN
    {LEFT_SHIN,   -.05f,  .16f, -PI/2, -2.2f, -1.1f,  25,  .026f,  0,     false}, // LEFT_FOOT
    {TORSO,         0,    .29f,  .22f, -1.4f,  1.4f,  12,  .026f,  0.08f, true }, // LEFT_ARM
    {LEFT_ARM,      0,    .26f, -.43f, -2.2f,  0.0f,  12,  .026f,  0.08f, true }, // LEFT_FOREARM
    {TORSO,         0,    .46f,  .20f, -1.3f,  1.3f,  25,  .026f,  1.0f,  false}, // RIGHT_THIGH
    {RIGHT_THIGH,   0,    .45f,  .40f,  0.0f,  2.3f,  25,  .026f,  1.0f,  false}, // RIGHT_SHIN
    {RIGHT_SHIN,  -.05f,  .16f, -PI/2, -2.2f, -1.1f,  25,  .026f,  0,     false}, // RIGHT_FOOT
    {TORSO,         0,    .29f, -.22f, -1.4f,  1.4f,  12,  .026f,  0.08f, true }, // RIGHT_ARM
    {RIGHT_ARM,     0,    .26f, -.87f, -2.2f,  0.0f,  12,  .026f,  0.08f, true }, // RIGHT_FOREARM
    {TORSO,         0,   -.08f,  .036f,-0.9f,  0.9f,  10,  .100f,  0,     true }, // HEAD
};

struct Log { float perf, score, episode_length, n; };
struct Env {
    Log log;
    Agent agents[1];
    int tag, boundary_reached, num_agents, tick;
    unsigned int rng;
    b2WorldId world;
    b2BodyId bodies[BODY_COUNT];
    b2JointId joints[BODY_COUNT];
    Texture2D head;
    int rendering;
};

void observe(Env* env) {
    float* obs = env->agents[0].observations;
    b2BodyId torso = env->bodies[TORSO];
    b2Vec2 vel = b2Body_GetLinearVelocity(torso);
    obs[0] = b2Body_GetPosition(torso).y;
    obs[1] = b2Rot_GetAngle(b2Body_GetRotation(torso));
    obs[2] = vel.x;
    obs[3] = vel.y;
    obs[4] = b2Body_GetAngularVelocity(torso);
    for (int i = 1; i < BODY_COUNT; i++) {
        int k = 5 + 2*(i - 1);
        obs[k] = b2RevoluteJoint_GetAngle(env->joints[i]);
        obs[k + 1] = b2Body_GetAngularVelocity(env->bodies[i])
            - b2Body_GetAngularVelocity(env->bodies[parts[i].parent]);
    }
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    b2WorldDef world = b2DefaultWorldDef();
    world.gravity = (b2Vec2){0, 9.81f};
    world.enableSleep = false;
    env->world = b2CreateWorld(&world);
    assert(!B2_IS_NULL(env->world));

    b2BodyDef body = b2DefaultBodyDef();
    b2ShapeDef shape = b2DefaultShapeDef();
    shape.material.friction = 1.0f;
    b2BodyId ground = b2CreateBody(env->world, &body);
    b2Polygon floor = b2MakeOffsetBox(10000, 1, (b2Vec2){0, 1}, b2Rot_identity);
    b2CreatePolygonShape(ground, &shape, &floor);

    body.type = b2_dynamicBody;
    body.angularDamping = .2f;
    shape.filter.groupIndex = -1; // Runner parts collide only with the ground.
    b2Transform start[BODY_COUNT];
    for (int i = 0; i < BODY_COUNT; i++) {
        Part p = parts[i];
        bool hip = i == TORSO || i == LEFT_THIGH || i == RIGHT_THIGH;
        b2Vec2 anchor = {0, hip ? 0 : parts[p.parent].end};
        body.position = i == TORSO ? (b2Vec2){0, -.95f}
            : b2TransformPoint(start[p.parent], anchor);
        body.rotation = b2MakeRot(p.angle);
        start[i] = (b2Transform){body.position, body.rotation};
        env->bodies[i] = b2CreateBody(env->world, &body);

        shape.density = p.density;
        if (i == HEAD) {
            b2Circle head = {{0, p.end}, p.radius};
            b2CreateCircleShape(env->bodies[i], &shape, &head);
        } else {
            b2Capsule bone = {{0, p.start}, {0, p.end}, p.radius};
            b2CreateCapsuleShape(env->bodies[i], &shape, &bone);
        }
        if (i == TORSO) {
            continue;
        }

        b2RevoluteJointDef joint = b2DefaultRevoluteJointDef();
        joint.base.bodyIdA = env->bodies[p.parent];
        joint.base.bodyIdB = env->bodies[i];
        joint.base.localFrameA = (b2Transform){anchor, b2Rot_identity};
        joint.base.localFrameB = (b2Transform){{0, 0}, b2Rot_identity};
        joint.enableLimit = true;
        joint.lowerAngle = p.lo;
        joint.upperAngle = p.hi;
        if (i == LEFT_FOOT || i == RIGHT_FOOT || i == HEAD) {
            joint.enableSpring = true;
            joint.targetAngle = i == HEAD ? 0.0f : -PI/2;
            joint.hertz = i == HEAD ? 4.0f : 5.0f;
            joint.dampingRatio = .7f;
        } else {
            joint.enableMotor = true;
            joint.maxMotorTorque = p.brake;
        }
        env->joints[i] = b2CreateRevoluteJoint(env->world, &joint);
    }
}

float randf(Env* env, float lo, float hi) {
    return lo + ((float)rand_r(&env->rng) / (float)RAND_MAX) * (hi - lo);
}

void puf_reset(Env* env) {
    env->tick = 0;
    bool mirror = rand_r(&env->rng) & 1;
    b2Transform xf[BODY_COUNT];
    float angles[BODY_COUNT];
    for (int i = 0; i < BODY_COUNT; i++) {
        b2Body_Disable(env->bodies[i]);
    }
    for (int i = 0; i < BODY_COUNT; i++) {
        Part p = parts[i];
        int src = mirror && i >= LEFT_THIGH && i <= RIGHT_FOREARM
            ? (i <= LEFT_FOREARM ? i + 5 : i - 5) : i;
        float angle = parts[src].angle + randf(env, -0.08f, 0.08f);
        if (i != TORSO) {
            float rel = fminf(fmaxf(angle - angles[p.parent], p.lo + 0.02f), p.hi - 0.02f);
            angle = angles[p.parent] + rel;
        }
        angles[i] = angle;
        bool hip = i == TORSO || i == LEFT_THIGH || i == RIGHT_THIGH;
        b2Vec2 anchor = {0, hip ? 0 : parts[p.parent].end};
        b2Vec2 pos = i == TORSO
            ? (b2Vec2){0, -.97f + randf(env, -0.02f, 0.02f)}
            : b2TransformPoint(xf[p.parent], anchor);
        xf[i] = (b2Transform){pos, b2MakeRot(angle)};
        b2BodyId body = env->bodies[i];
        b2Body_SetTransform(body, xf[i].p, xf[i].q);
        b2Body_Enable(body);
        b2Body_SetLinearVelocity(body, (b2Vec2){0, 0});
        b2Body_SetAngularVelocity(body, 0);
    }
    observe(env);
}

void drive(Env* env, int i, float input, float speed, float torque) {
    b2RevoluteJoint_SetMotorSpeed(env->joints[i], input*speed);
    b2RevoluteJoint_SetMaxMotorTorque(env->joints[i], input != 0 ? torque : parts[i].brake);
}

float ragdoll_action(Env* env, int i) {
    if (env->rendering && IsKeyDown(KEY_LEFT_SHIFT)) {
        int keys[] = {KEY_Q, KEY_W, KEY_O, KEY_P};
        return IsKeyDown(keys[i]);
    }
    return env->agents[0].actions[i];
}

void puf_step(Env* env) {
    Agent* agent = &env->agents[0];
    float thigh = ragdoll_action(env, 0) - ragdoll_action(env, 1);
    float calf = ragdoll_action(env, 2) - ragdoll_action(env, 3);
    float start = b2Body_GetPosition(env->bodies[TORSO]).x;
    drive(env, LEFT_THIGH,   thigh, 5.5f, 30.0f);
    drive(env, RIGHT_THIGH, -thigh, 5.5f, 30.0f);
    drive(env, LEFT_ARM,    -thigh, 3.0f,  1.2f);
    drive(env, RIGHT_ARM,    thigh, 3.0f,  1.2f);
    drive(env, LEFT_SHIN,    calf,  6.5f, 30.0f);
    drive(env, RIGHT_SHIN,  -calf,  6.5f, 30.0f);
    b2World_EnableWarmStarting(env->world, env->tick > 0);
    b2World_Step(env->world, 1.0f/60.0f, 4);
    env->tick++;

    float distance = b2Body_GetPosition(env->bodies[TORSO]).x;
    bool done = distance >= FINISH_DISTANCE ||
        distance < MIN_DISTANCE || env->tick >= MAX_STEPS;
    for (int i = 0; !done && i < BODY_COUNT; i++) {
        if (!parts[i].falls) {
            continue;
        }
        b2ContactData contacts[4];
        int count = b2Body_GetContactData(env->bodies[i], contacts, 4);
        for (int c = 0; !done && c < count; c++) {
            for (int p = 0; !done && p < contacts[c].manifold.pointCount; p++) {
                b2ManifoldPoint pt = contacts[c].manifold.points[p];
                done = pt.separation <= 0 || pt.normalImpulse > 0;
            }
        }
    }
    agent->rewards[0] = distance - start;
    agent->terminals[0] = done;
    if (done) {
        env->log.score += distance;
        env->log.perf += fminf(fmaxf(distance, 0.0f), FINISH_DISTANCE)/FINISH_DISTANCE;
        env->log.episode_length += env->tick;
        env->log.n++;
        puf_reset(env);
    } else {
        observe(env);
    }
}

Vector2 screen_pos(float hip_x, b2Vec2 pos) {
    return (Vector2){320 + 150*(pos.x - hip_x), 350 + 150*pos.y};
}

void puf_render(Env* env) {
    if (!env->rendering) {
        InitWindow(800, 400, "Puffer Ragdoll");
        SetTargetFPS(60);
        env->head = LoadTexture("resources/shared/puffers_128.png");
        env->rendering = 1;
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    if (IsKeyPressed(KEY_TAB)) {
        ToggleFullscreen();
    }
    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});
    DrawLine(0, 350, 800, 350, LIGHTGRAY);
    float hip_x = b2Body_GetPosition(env->bodies[TORSO]).x;
    int metre = floorf(hip_x);
    for (int m = metre - 2; m <= metre + 4; m++) {
        int x = screen_pos(hip_x, (b2Vec2){m, 0}).x;
        Color col = m == FINISH_DISTANCE ? GOLD : LIGHTGRAY;
        DrawLine(x, m == FINISH_DISTANCE ? 200 : 350, x, 358, col);
        DrawText(TextFormat("%d m", m), x, 360, 14, col);
    }
    for (int i = HEAD - 1; i >= 0; i--) {
        b2BodyId body = env->bodies[i];
        Vector2 a = screen_pos(hip_x, b2Body_GetWorldPoint(body, (b2Vec2){0, parts[i].start}));
        Vector2 b = screen_pos(hip_x, b2Body_GetWorldPoint(body, (b2Vec2){0, parts[i].end}));
        DrawLineEx(a, b, 6, i >= RIGHT_THIGH && i <= RIGHT_FOREARM ? DARKGRAY : RAYWHITE);
    }
    b2BodyId head_body = env->bodies[HEAD];
    Vector2 head = screen_pos(hip_x, b2Body_GetWorldPoint(head_body, (b2Vec2){0, parts[HEAD].end}));
    DrawTexturePro(env->head, (Rectangle){0, 0, 128, 128},
        (Rectangle){head.x, head.y, 44, 44}, (Vector2){22, 22},
        b2Rot_GetAngle(b2Body_GetRotation(head_body))*RAD2DEG, WHITE);
    const char* labels[] = {"Q", "W", "O", "P"};
    for (int i = 0; i < NUM_ATNS; i++) {
        Color col = ragdoll_action(env, i) > .5f ? GOLD : DARKGRAY;
        DrawText(labels[i], 680 + 26*i, 16, 22, col);
    }
    DrawText(TextFormat("%.1f m   Hold Shift: Q/W thighs  O/P calves", hip_x),
        16, 16, 18, RAYWHITE);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env* env) {
    b2DestroyWorld(env->world);
    if (env->rendering) {
        UnloadTexture(env->head);
        CloseWindow();
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "score", log->score);
    dict_set(out, "perf", log->perf);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
}
