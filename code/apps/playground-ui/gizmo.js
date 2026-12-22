"use strict";

// The server supplies the exact free-camera basis used to render the viewport.
// Coordinates are normalized to the image until the final SVG drawing step.
const Gizmo = (() => {
  const axes = ["x", "y", "z"];
  const dot = (a,b) => a.reduce((sum,n,i) => sum + n*b[i], 0);
  const diff = (a,b) => a.map((n,i) => n-b[i]);
  const offset = (a,b,t) => a.map((n,i) => n+b[i]*t);
  const cross = (a,b) => a[0]*b[1] - a[1]*b[0];

  function projection(view, center) {
    const {eye, forward, right, up} = view;
    const depth = dot(diff(center,eye),forward);
    const project = p => {
      const d = diff(p,eye), z = dot(d,forward);
      return [.5 + dot(d,right)/dot(right,right)/z, .5 - dot(d,up)/dot(up,up)/z];
    };
    const origin = project(center);
    // Derivatives of perspective projection at the pivot, per world metre.
    const vectors = axes.map((_,i) => [
      (right[i]/dot(right,right) - (origin[0]-.5)*forward[i])/depth,
      (-up[i]/dot(up,up) - (origin[1]-.5)*forward[i])/depth,
    ]);
    return {project, origin, depth, vectors};
  }

  function transform(view, item, handle, rotate, start, end, snap) {
    const center = view.centers[item.id], {origin, depth, vectors} = projection(view,center);
    const [x,y,z] = item.pose;
    const command = {id:item.id,x,y};
    if (!view.grounded.includes(item.id)) command.z = z;
    const i = axes.indexOf(handle);
    const round = (n,step) => snap ? Math.round(n/step)*step : n;
    let hint;
    if (handle === "xy") {
      const plane = p => {
        const ray = offset(offset(view.forward,view.right,p.x-.5),view.up,.5-p.y);
        const distance = (center[2]-view.eye[2])/ray[2];
        return offset(view.eye,ray,distance > 0 && distance < 10 ? distance : depth);
      };
      const [dx,dy] = diff(plane(end),plane(start));
      command.x = round(x+dx,.01);
      command.y = round(y+dy,.01);
      hint = "XY · " + command.x.toFixed(3) + ", " + command.y.toFixed(3) + " m";
    } else if (rotate) {
      const a = vectors[(i+1)%3], b = vectors[(i+2)%3];
      const det = cross(a,b);
      const angle = p => {
        const r = diff([p.x,p.y],origin);
        return Math.atan2(cross(a,r), cross(r,b));
      };
      let degrees = (angle(end)-angle(start))*180/Math.PI;
      if (Math.abs(det) < .06*Math.max(dot(a,a),dot(b,b))) {
        // A ring viewed edge-on has no unique polar angle. Slide along it.
        const v = dot(a,a) > dot(b,b) ? a : b;
        degrees = dot([end.x-start.x,end.y-start.y],v)/Math.sqrt(dot(v,v))*720;
      }
      command.degrees = round(((degrees%360 + 540)%360)-180,15);
      command.axis = handle;
      hint = handle.toUpperCase() + " · " + command.degrees.toFixed(1) + "°";
    } else {
      const v = vectors[i];
      const delta = [end.x-start.x,end.y-start.y];
      // Correct for the axis approaching or receding from the camera.
      const along = p => {
        const d = dot(diff([p.x,p.y],origin),v)/dot(v,v);
        return d/Math.max(.05,1-d*view.forward[i]/depth);
      };
      const distance = dot(v,v) < .012 ? -delta[1]*depth : along(end)-along(start);
      const target = round(item.pose[i]+distance,.01);
      command[handle] = i === 2 ? Math.max(.7,target) : target;
      hint = handle.toUpperCase() + " · " + target.toFixed(3) + " m";
    }
    return {command,hint};
  }

  function node(parent, name, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg",name);
    for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
    parent.append(el);
    return el;
  }

  function badge(group, axis, transform) {
    const label = node(group,"g",{transform});
    node(label,"circle",{r:9});
    node(label,"text",{y:4,"text-anchor":"middle"}).textContent = axis.toUpperCase();
  }

  function draw(root, view, center, rotate, active) {
    root.replaceChildren();
    if (!center) return;
    const {project, depth, origin, vectors} = projection(view,center);
    if (depth <= 0) return;
    const w = root.clientWidth, h = root.clientHeight;
    const pixel = p => [p[0]*w,p[1]*h];
    const [cx,cy] = pixel(origin);
    const radius = Math.max(50, Math.min(78,h*.16));
    const worldRadius = radius*depth*Math.sqrt(dot(view.up,view.up))/h;
    const rings = [];
    for (const [i,axis] of axes.entries()) {
      const group = node(root,"g",{"data-handle":axis, class:active === axis ? "active" : ""});
      node(group,"title",{}).textContent = (rotate ? "Rotate around " : "Move along ") + axis.toUpperCase();
      const path = d => {
        node(group,"path",{d,class:"hit"});
        node(group,"path",{d,class:"line"});
      };
      if (rotate) {
        const points = [];
        for (let k=0; k<96; k++) {
          const t = k*Math.PI/48, p = center.slice();
          p[(i+1)%3] += Math.cos(t)*worldRadius;
          p[(i+2)%3] += Math.sin(t)*worldRadius;
          points.push(pixel(project(p)));
        }
        path("M"+points.map(p=>p.map(n=>n.toFixed(1))).join("L")+"Z");
        rings.push({group,axis,points});
      } else {
        const [dx,dy] = pixel(vectors[i]);
        const length = Math.hypot(dx,dy);
        const angle = length < 20 ? -90 : Math.atan2(dy,dx)*180/Math.PI;
        const size = Math.max(radius*.68,Math.min(radius*1.25,worldRadius*length*1.2));
        group.setAttribute("transform","translate("+cx+" "+cy+") rotate("+angle+")");
        path("M8 0H"+size);
        node(group,"path",{d:"M"+size+" 0l-13 -6v12Z",class:"head"});
        badge(group,axis,"translate("+(size+12)+" 0) rotate("+(-angle)+")");
      }
    }
    // Place each label on a visible arc away from the other two rings.
    for (const ring of rings) {
      const others = rings.filter(r=>r!==ring).flatMap(r=>r.points);
      others.push([cx,cy]);
      let best = -1, point;
      for (let k=0; k<ring.points.length; k+=4) {
        const [x,y] = ring.points[k];
        if (x<10 || x>w-10 || y<10 || y>h-10) continue;
        const score = Math.min(...others.map(([u,v])=>(x-u)**2+(y-v)**2));
        if (score>best) { best = score; point = [x,y]; }
      }
      if (point) badge(ring.group,ring.axis,"translate("+point+")");
    }
    const hub = node(root,"g",{"data-handle":"xy",class:active === "xy" ? "active" : ""});
    node(hub,"title",{}).textContent = "Move on the XY plane";
    node(hub,"circle",{cx,cy,r:8});
    node(hub,"circle",{cx,cy,r:3,class:"pin"});
  }

  return {draw,transform};
})();
