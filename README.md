### 4 step RT pipeline that kinda describes how RT works fundamentally
1. Generate ray: Shoot a ray from the camera through pixel coords (x,y) into the "3D World"
2. Intersect: Find the closest object along the ray. If nothing is hit, return skybox color
3. Shade: At a given hit point, calculate the surface normal, check if a shadow ray to the light is blocked, and compute brightness (ambient + diffuse)
4. Bounce: Reflect the ray off the surface, scale down its energy by reflectivity of objects, repeat. 

<img src="assets/0_Yylz84_rR4psHYOv.webp" alt="4-step ray tracing pipeline diagram" style="background-color: white; padding: 12px; border-radius: 6px; margin-top: 20px; display: block;" />
