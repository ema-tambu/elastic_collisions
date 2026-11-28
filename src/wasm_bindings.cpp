// WebAssembly entry point: exposes the event-driven engine to JavaScript.
//
// Build with Emscripten (see build_web.sh). The browser never time-steps the
// physics: a shot runs the full exact simulation here and returns the list of
// collision events; the renderer reconstructs intermediate frames analytically.

#include "table.h"
#include <emscripten/bind.h>
#include <emscripten/val.h>

using namespace emscripten;

class WebTable {
public:
    WebTable(double width, double height, double max_velocity, double mu, double g)
        : table(width, height, max_velocity, 1e-12)
    {
        table.collision_engine.mu = mu;
        table.collision_engine.g = g;
        table.collision_engine.verbose = false;
        table.verbose = false;
        table.keep_history = true;
    }

    int addDisk(double x, double y, double radius, double mass) {
        Disk<double> d;
        d.id = static_cast<int>(table.disks.size());
        d.radius = radius;
        d.mass = mass;
        d.center = {x, y};
        d.velocity = {0.0, 0.0};
        table.add_disk(d);
        return d.id;
    }

    // Geometry: drop the default infinite table sides, then add solid wall
    // segments and fixed posts (e.g. a pitch with goal mouths and nets).
    void clearWalls() { table.walls.clear(); table.posts.clear(); }
    void addWall(double x0, double y0, double x1, double y1) { table.add_wall_segment(x0, y0, x1, y1); }
    void addPost(double x, double y, double radius) { table.add_post(x, y, radius); }

    int diskCount() const { return static_cast<int>(table.disks.size()); }

    // Kick disk `index` with power in [0, 1] (fraction of max_velocity) and
    // angle in degrees, then evolve until everything is at rest.
    // Returns a Float64Array of records [t, x0, y0, vx0, vy0, x1, ...],
    // the first one being the state right after the kick.
    val shoot(int index, double power, double angle_degrees) {
        if (index < 0 || index >= diskCount()) return val::null();
        table.history.clear();
        table.kick_disk(index, power, angle_degrees);
        return toFloat64Array(table.history);
    }

    // Current state as a single record (same layout as one shoot() record).
    val state() {
        std::vector<double> rec;
        rec.push_back(table.global_time);
        for (const auto& d : table.disks) {
            rec.insert(rec.end(), {d.center[0], d.center[1], d.velocity[0], d.velocity[1]});
        }
        return toFloat64Array(rec);
    }

    void setPosition(int index, double x, double y) {
        if (index < 0 || index >= diskCount()) return;
        table.disks[index].center = {x, y};
        table.disks[index].velocity = {0.0, 0.0};
    }

    double radius(int index) const { return table.disks.at(index).radius; }
    double mass(int index) const { return table.disks.at(index).mass; }
    double mu() const { return table.collision_engine.mu; }
    double g() const { return table.collision_engine.g; }
    double energy() const { return table.system_energy(); }

private:
    Table<double> table;

    static val toFloat64Array(const std::vector<double>& v) {
        // Copy out of the wasm heap so the JS side owns the data.
        return val::global("Float64Array").new_(typed_memory_view(v.size(), v.data()));
    }
};

EMSCRIPTEN_BINDINGS(collision_engine) {
    class_<WebTable>("Table")
        .constructor<double, double, double, double, double>()
        .function("addDisk", &WebTable::addDisk)
        .function("diskCount", &WebTable::diskCount)
        .function("clearWalls", &WebTable::clearWalls)
        .function("addWall", &WebTable::addWall)
        .function("addPost", &WebTable::addPost)
        .function("shoot", &WebTable::shoot)
        .function("state", &WebTable::state)
        .function("setPosition", &WebTable::setPosition)
        .function("radius", &WebTable::radius)
        .function("mass", &WebTable::mass)
        .function("mu", &WebTable::mu)
        .function("g", &WebTable::g)
        .function("energy", &WebTable::energy);
}
