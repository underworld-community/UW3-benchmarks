"""Generate the inherited rounded notch and its Gmsh physical groups."""

import gmsh

MESH_SIZES = {
    1: (0.25, 0.15, 0.1, 0.25, 0.15),
    2: (0.1, 0.05, 0.03, 0.1, 0.05),
    3: (0.06, 0.03, 0.015, 0.04, 0.02),
    4: (0.04, 0.005, 0.003, 0.02, 0.01),
}


def write_notch_mesh(path, level):
    cl_1, cl_2, cl_2a, cl_3, cl_4 = MESH_SIZES[level]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("Notch")
        Point1 = gmsh.model.geo.addPoint(-2, -1, 0, cl_1)
        Point3 = gmsh.model.geo.addPoint(+2, -1, 0, cl_1)
        Point4 = gmsh.model.geo.addPoint(2, -0.75, 0, cl_1)
        Point5 = gmsh.model.geo.addPoint(2, 0, 0, cl_1)
        Point6 = gmsh.model.geo.addPoint(-2, 0, 0, cl_1)
        Point7 = gmsh.model.geo.addPoint(-2, -0.75, 0, cl_1)
        Point8 = gmsh.model.geo.addPoint(-0.08333333333329999, -0.75, 0, cl_2)
        Point9 = gmsh.model.geo.addPoint(0.08333333333329999, -0.75, 0, cl_2)
        Point10 = gmsh.model.geo.addPoint(0.08333333333329999, -0.6666666666667, 0, cl_2)
        Point11 = gmsh.model.geo.addPoint(-0.08333333333329999, -0.6666666666667, 0, cl_2)
        Point25 = gmsh.model.geo.addPoint(-0.75, 0, 0, cl_4)
        Point26 = gmsh.model.geo.addPoint(0.75, 0, 0, cl_4)
        Point27 = gmsh.model.geo.addPoint(0, 0, 0, cl_3)

        Line1 = gmsh.model.geo.addLine(Point1, Point3)
        Line2 = gmsh.model.geo.addLine(Point3, Point4)
        Line3 = gmsh.model.geo.addLine(Point4, Point5)
        Line4 = gmsh.model.geo.addLine(Point5, Point26)
        Line8 = gmsh.model.geo.addLine(Point26, Point27)
        Line9 = gmsh.model.geo.addLine(Point27, Point25)
        Line10 = gmsh.model.geo.addLine(Point25, Point6)
        Line6 = gmsh.model.geo.addLine(Point6, Point7)
        Line7 = gmsh.model.geo.addLine(Point7, Point1)

        Point12 = gmsh.model.geo.addPoint(-0.1033333333333, -0.75, 0, cl_2a)
        Point13 = gmsh.model.geo.addPoint(-0.0833333333333, -0.73, 0, cl_2a)
        Point14 = gmsh.model.geo.addPoint(-0.0833333333333, -0.686666666666666, 0, cl_2a)
        Point15 = gmsh.model.geo.addPoint(-0.0633333333333, -0.666666666666666, 0, cl_2a)
        Point16 = gmsh.model.geo.addPoint(0.0633333333333, -0.666666666666666, 0, cl_2a)
        Point17 = gmsh.model.geo.addPoint(0.0833333333333, -0.686666666666666, 0, cl_2a)
        Point18 = gmsh.model.geo.addPoint(0.0833333333333, -0.73, 0, cl_2a)
        Point19 = gmsh.model.geo.addPoint(0.1033333333333, -0.75, 0, cl_2a)
        Point20 = gmsh.model.geo.addPoint(-0.103333333333333, -0.73, 0, cl_2a)
        Point21 = gmsh.model.geo.addPoint(-0.063333333333333, -0.686666666666666, 0, cl_2a)
        Point22 = gmsh.model.geo.addPoint(0.063333333333333, -0.686666666666666, 0, cl_2a)
        Point24 = gmsh.model.geo.addPoint(0.103333333333333, -0.73, 0, cl_2a)

        Circle22 = gmsh.model.geo.addCircleArc(Point12, Point20, Point13)
        Circle23 = gmsh.model.geo.addCircleArc(Point14, Point21, Point15)
        Circle24 = gmsh.model.geo.addCircleArc(Point16, Point22, Point17)
        Circle25 = gmsh.model.geo.addCircleArc(Point18, Point24, Point19)

        Line26 = gmsh.model.geo.addLine(Point7, Point12)
        Line27 = gmsh.model.geo.addLine(Point13, Point14)
        Line28 = gmsh.model.geo.addLine(Point15, Point16)
        Line29 = gmsh.model.geo.addLine(Point17, Point18)
        Line30 = gmsh.model.geo.addLine(Point19, Point4)

        LineLoop31 = gmsh.model.geo.addCurveLoop(
            [
                Line1,
                Line2,
                -Line30,
                -Circle25,
                -Line29,
                -Circle24,
                -Line28,
                -Circle23,
                -Line27,
                -Circle22,
                -Line26,
                Line7,
            ],
        )

        LineLoop33 = gmsh.model.geo.addCurveLoop(
            [
                Line6,
                Line26,
                Circle22,
                Line27,
                Circle23,
                Line28,
                Circle24,
                Line29,
                Circle25,
                Line30,
                Line3,
                Line4,
                Line8,
                Line9,
                Line10,
            ],
        )

        Surface32 = gmsh.model.geo.addPlaneSurface([LineLoop31])
        Surface34 = gmsh.model.geo.addPlaneSurface([LineLoop33])

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [Line1], tag=3, name="Bottom")
        gmsh.model.addPhysicalGroup(1, [Line2, Line3], tag=2, name="Right")
        gmsh.model.addPhysicalGroup(1, [Line7, Line6], tag=1, name="Left")
        gmsh.model.addPhysicalGroup(1, [Line4, Line8, Line9, Line10], tag=4, name="Top")

        gmsh.model.addPhysicalGroup(
            1,
            [
                Line26,
                Circle22,
                Line27,
                Circle23,
                Line28,
                Circle24,
                Line29,
                Circle25,
                Line30,
            ],
            tag=5,
            name="InnerBoundary",
        )

        gmsh.model.addPhysicalGroup(2, [Surface32], tag=100, name="Weak")
        gmsh.model.addPhysicalGroup(2, [Surface34], tag=101, name="Strong")

        gmsh.model.mesh.generate(2)

        gmsh.write(str(path))
    finally:
        gmsh.finalize()
